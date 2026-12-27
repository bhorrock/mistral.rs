//! Staged evaluation of a local GGUF model through the public agent API.
use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use mistralrs::{Agent, AgentBuilder, GgufModelBuilder, MemoryGoal, Model};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

mod cases;
mod context;
mod delegate;
mod inference;
mod remote;
mod score;
mod tools;

use cases::{Case, Suite};
use delegate::{Check, Event, Expert, Handoff, Policy, Reason};
use remote::{Endpoint, RemoteAgent, Server};
use score::{Observed, Scored};
use tools::{Aids, MockState, SharedState};

const MAX_ITERATIONS: usize = 8;
const EXPERT_MAX_TOKENS: usize = 4096;
const SYSTEM_PROMPT: &str = "You control a small robot through the provided tools. \
Call a tool only when the request needs one. Never guess a missing value: if a required value is \
missing, ambiguous or not allowed by the tool, ask the user instead of calling it. \
If a tool returns an error, follow the advice in the error. \
When the work is done, answer in one short sentence that includes any values the tools returned.";

const ASK_USER_PROMPT: &str = " To ask the user something, call ask_user.";

/// A runs a build of milestone 1; B and C run milestone 2.
#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Config {
    A,
    B,
    C,
}

impl Config {
    fn strict(self) -> Option<bool> {
        match self {
            Self::A => None,
            Self::B => Some(false),
            Self::C => Some(true),
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Stage 1: loading, generation, history and context growth.
    Inference {
        #[arg(long, value_delimiter = ',', default_value = "1000,2000,4000,8000")]
        context: Vec<usize>,
    },
    /// Write token ids and logits for scripts/compare_logits.py.
    Logits,
    /// Stage 2: one full agent cycle per tool.
    Smoke {
        #[arg(long, value_enum, default_value = "c", ignore_case = true)]
        config: Config,
    },
    /// Stage 3: the 120-case tool-calling suite.
    Tools {
        #[arg(long, value_enum, ignore_case = true)]
        config: Config,
        /// Run one category only.
        #[arg(long)]
        category: Option<String>,
        #[arg(long, value_enum, default_value = "planned")]
        suite: Suite,
    },
    /// Stage 4: recall, tool choice, caching and recovery in long conversations.
    Context {
        /// Conversation lengths to test, in prompt tokens.
        #[arg(long, value_delimiter = ',', default_value = "1000,2000,4000,8000")]
        lengths: Vec<usize>,
        #[arg(long, value_enum, default_value = "c", ignore_case = true)]
        config: Config,
    },
}

#[derive(Parser)]
struct Args {
    /// Directory holding the GGUF file.
    #[arg(long)]
    model_dir: Option<String>,
    #[arg(long)]
    file: Option<String>,
    /// Root of an OpenAI-compatible API to test instead of a local model, such as http://host:8000/v1.
    #[arg(long, conflicts_with_all = ["model_dir", "file", "cpu", "kv_tokens"])]
    server: Option<String>,
    /// Model name on the server; may be left out when it lists only one.
    #[arg(long, requires = "server")]
    server_model: Option<String>,
    /// Environment variable that holds the server's API key.
    #[arg(long, requires = "server")]
    api_key_env: Option<String>,
    /// Ask the server to enforce tool schemas too; arguments are always checked here in config C.
    #[arg(long, requires = "server")]
    server_strict: bool,
    /// JSON report path.
    #[arg(long)]
    output: PathBuf,
    /// Label for the source revision under test, such as a commit id.
    #[arg(long)]
    revision: String,
    #[arg(long)]
    cpu: bool,
    #[arg(long, default_value_t = 16384)]
    max_model_len: usize,
    #[arg(long, default_value_t = 180)]
    case_timeout_secs: u64,
    /// Limit generated tokens per agent step; unset leaves the agent's default.
    #[arg(long)]
    max_tokens_per_step: Option<usize>,
    /// OpenAI-compatible API of a stronger model that can take over a request; it always thinks first.
    #[arg(long)]
    delegate_server: Option<String>,
    /// Model name on the delegate server; may be left out when it lists only one.
    #[arg(long, requires = "delegate_server")]
    delegate_model: Option<String>,
    /// Give the model under test a delegate tool, with this instruction on when to use it.
    #[arg(long, value_enum, requires = "delegate_server")]
    delegate_policy: Option<Policy>,
    /// Have the stronger model approve these calls before they run; a refusal hands over the request.
    #[arg(long, value_enum, requires = "delegate_server")]
    check: Option<Check>,
    /// Hand over when a call was rejected or failed, or a reply was cut off.
    #[arg(long, requires = "delegate_server")]
    escalate: bool,
    /// Limit the GPU KV cache to this many tokens; unset uses the library default.
    #[arg(long)]
    kv_tokens: Option<usize>,
    /// Let the model reason before each reply.
    #[arg(long)]
    thinking: bool,
    /// Offer an ask_user tool for unclear or impossible requests.
    #[arg(long)]
    ask_user: bool,
    /// Repeat failed calls that are safe to repeat; movement is never repeated.
    #[arg(long)]
    auto_retry: bool,
    /// Refuse movement unless the user's request gives a distance.
    #[arg(long)]
    distance_check: bool,
    #[command(subcommand)]
    command: Command,
}

enum Core {
    Local(Box<Agent>),
    Remote(Box<RemoteAgent>),
}

impl Core {
    async fn run(&self, history: &[Value], prompt: &str, observed: &mut Observed) -> Result<()> {
        match self {
            Self::Local(agent) => {
                anyhow::ensure!(
                    history.is_empty(),
                    "the agent API takes no earlier messages"
                );
                *observed = Observed::from_response(&agent.run(prompt).await?);
                Ok(())
            }
            Self::Remote(agent) => agent.run(history, prompt, observed).await,
        }
    }
}

struct Runner {
    core: Core,
    state: SharedState,
    expert: Option<Expert>,
    /// Messages from before the request.
    history: Vec<Value>,
    /// Handovers and calls to approve, sent by the core's tools.
    events: UnboundedReceiver<Event>,
}

impl Runner {
    async fn run(&mut self, prompt: &str, observed: &mut Observed) -> Result<()> {
        let start = Instant::now();
        let Some(expert) = &self.expert else {
            return self.core.run(&self.history, prompt, observed).await;
        };
        // A case that timed out may have left one behind.
        while self.events.try_recv().is_ok() {}
        let mut checks = Vec::new();
        let stopped = {
            let attempt = self.core.run(&self.history, prompt, observed);
            tokio::pin!(attempt);
            loop {
                tokio::select! {
                    outcome = &mut attempt => break outcome.map(|()| None),
                    Some(event) = self.events.recv() => match event {
                        Event::HandOver(brief) => break Ok(Some((Reason::Chosen, brief))),
                        Event::Review(call, approve) => {
                            let done = self.state.lock().unwrap().executions.clone();
                            let verdict = match expert.review(&self.history, prompt, &call, &done).await {
                                Ok(verdict) => verdict,
                                Err(error) => break Err(error),
                            };
                            let approved = verdict.approved;
                            let brief = format!(
                                "planned {} {}, which a check refused: {}",
                                call.name, call.arguments, verdict.reply
                            );
                            checks.push(verdict);
                            if !approved {
                                break Ok(Some((Reason::Refused, brief)));
                            }
                            let _ = approve.send(());
                        }
                    },
                }
            }
        };
        observed.checks = checks;
        let (reason, brief) = match stopped? {
            Some((reason, brief)) => (reason, Some(brief)),
            None if expert.escalate => match delegate::trouble(observed) {
                Some(reason) => (reason, None),
                None => return Ok(()),
            },
            None => return Ok(()),
        };
        let mut core = std::mem::take(observed);
        observed.checks = std::mem::take(&mut core.checks);
        core.seconds = start.elapsed().as_secs_f64();
        core.executions = {
            let mut state = self.state.lock().unwrap();
            state.expert_active = true;
            state.executions.clone()
        };
        let request = delegate::expert_prompt(prompt, brief.as_deref(), &core.executions);
        observed.handoff = Some(Handoff {
            reason,
            brief,
            core: Box::new(core),
        });
        expert.agent.run(&self.history, &request, observed).await
    }
}

async fn run_case(
    runner: &mut Runner,
    state: &SharedState,
    case: &Case,
    limit: Duration,
) -> Scored {
    *state.lock().unwrap() = MockState {
        request: case.prompt.clone(),
        fault: case.fault.clone(),
        ..Default::default()
    };
    let start = Instant::now();
    let mut observed = Observed::default();
    let outcome = tokio::time::timeout(limit, runner.run(&case.prompt, &mut observed)).await;
    observed.error = match outcome {
        Ok(Ok(())) => None,
        Ok(Err(error)) => Some(format!("{error:#}")),
        Err(_) => Some(format!("timed out after {} s", limit.as_secs())),
    };
    observed.executions = state.lock().unwrap().executions.clone();
    observed.seconds = start.elapsed().as_secs_f64();
    Scored {
        score: score::score(case, &observed),
        case: case.clone(),
        observed,
    }
}

enum Backend {
    Local(Model),
    /// A local model driven by our own loop, so a request can follow a long conversation.
    Conversation(Arc<Model>),
    Remote(Server),
}

impl Backend {
    fn local(&self) -> Result<&Model> {
        match self {
            Self::Local(model) => Ok(model),
            Self::Conversation(model) => Ok(model),
            Self::Remote(_) => bail!("this command needs a local model, not --server"),
        }
    }
}

#[derive(Clone)]
struct ExpertSetup {
    server: Server,
    policy: Option<Policy>,
    check: Option<Check>,
    escalate: bool,
}

struct ToolRun {
    limit: Duration,
    max_tokens_per_step: Option<usize>,
    thinking: bool,
    server_strict: bool,
    aids: Aids,
}

fn runner(
    backend: Backend,
    state: &SharedState,
    config: Config,
    run: &ToolRun,
    expert: Option<ExpertSetup>,
) -> Runner {
    let mut system_prompt = SYSTEM_PROMPT.to_owned();
    if run.aids.ask_user {
        system_prompt.push_str(ASK_USER_PROMPT);
    }
    let mut tools = tools::register(state, config.strict(), run.aids);
    let (sender, events) = unbounded_channel();
    let guarded = |tools| {
        if run.aids.distance_check {
            tools::require_distance(tools, state)
        } else {
            tools
        }
    };
    let expert = expert.map(|setup| {
        let agent = RemoteAgent {
            endpoint: Endpoint::Server(setup.server),
            system_prompt: system_prompt.clone(),
            tools: guarded(tools.clone()),
            thinking: true,
            server_strict: run.server_strict,
            max_iterations: MAX_ITERATIONS,
            max_tokens_per_step: Some(EXPERT_MAX_TOKENS),
        };
        if let Some(policy) = setup.policy {
            tools.push(delegate::tool(config.strict(), sender.clone()));
            system_prompt.push_str(policy.prompt());
        }
        if let Some(check) = setup.check {
            tools = delegate::checked(std::mem::take(&mut tools), check, &sender);
        }
        Expert {
            agent,
            escalate: setup.escalate,
        }
    });
    let tools = guarded(tools);
    let own_loop = |endpoint, system_prompt, tools| {
        Core::Remote(Box::new(RemoteAgent {
            endpoint,
            system_prompt,
            tools,
            thinking: run.thinking,
            server_strict: run.server_strict,
            max_iterations: MAX_ITERATIONS,
            max_tokens_per_step: run.max_tokens_per_step,
        }))
    };
    let core = match backend {
        Backend::Remote(server) => own_loop(Endpoint::Server(server), system_prompt, tools),
        Backend::Conversation(model) => own_loop(Endpoint::Local(model), system_prompt, tools),
        Backend::Local(model) => {
            let mut builder = AgentBuilder::new(model)
                .with_enable_thinking(run.thinking)
                .with_max_iterations(MAX_ITERATIONS)
                // Sequential execution keeps the log in the order the model asked for.
                .with_parallel_tool_execution(false)
                .with_system_prompt(system_prompt);
            if let Some(max_tokens) = run.max_tokens_per_step {
                builder = builder.with_max_tokens_per_step(max_tokens);
            }
            for tool in tools {
                builder = builder.register_tool(tool);
            }
            Core::Local(Box::new(builder.build()))
        }
    };
    Runner {
        core,
        state: Arc::clone(state),
        expert,
        history: Vec::new(),
        events,
    }
}

async fn run_tools(
    backend: Backend,
    config: Config,
    cases: Vec<Case>,
    run: &ToolRun,
    expert: Option<ExpertSetup>,
) -> (Value, bool) {
    let state = SharedState::default();
    let mut runner = runner(backend, &state, config, run, expert);
    let mut rows = Vec::new();
    for case in &cases {
        let row = run_case(&mut runner, &state, case, run.limit).await;
        let verdict = if row.score.completed { "PASS" } else { "FAIL" };
        println!("{verdict} {} {:.1}s", case.id, row.observed.seconds);
        rows.push(row);
    }
    let summary = score::summarize(&rows);
    println!("{:#}", summary.value["total"]);
    (
        json!({"summary": summary.value, "cases": rows}),
        summary.passed,
    )
}

async fn connect(args: &Args) -> Result<Backend> {
    if let Some(url) = &args.server {
        let key = match &args.api_key_env {
            Some(name) => Some(std::env::var(name).with_context(|| format!("reading {name}"))?),
            None => None,
        };
        let server = Server::connect(url, args.server_model.clone(), key).await?;
        return Ok(Backend::Remote(server));
    }
    let (Some(dir), Some(file)) = (&args.model_dir, &args.file) else {
        bail!("pass --model-dir and --file, or --server");
    };
    let mut builder = GgufModelBuilder::new(dir, vec![file])
        .with_max_num_seqs(1)
        .with_max_model_len(args.max_model_len)
        .with_logging();
    if args.cpu {
        builder = builder.with_force_cpu();
    }
    if let Some(tokens) = args.kv_tokens {
        builder = builder.with_memory_goal(MemoryGoal::KvTokens(tokens));
    }
    Ok(Backend::Local(builder.build().await?))
}

#[tokio::main]
async fn main() -> Result<ExitCode> {
    let args = Args::parse();
    let start = Instant::now();
    let backend = connect(&args).await?;
    let server = match &backend {
        Backend::Remote(server) => server.details.clone(),
        Backend::Local(_) | Backend::Conversation(_) => Value::Null,
    };
    let expert = match &args.delegate_server {
        Some(url) => {
            anyhow::ensure!(
                args.escalate || args.delegate_policy.is_some() || args.check.is_some(),
                "--delegate-server needs --delegate-policy, --check or --escalate"
            );
            Some(ExpertSetup {
                server: Server::connect(url, args.delegate_model.clone(), None).await?,
                policy: args.delegate_policy,
                check: args.check,
                escalate: args.escalate,
            })
        }
        None => None,
    };
    let expert_details = expert.as_ref().map(|expert| {
        json!({
            "server": expert.server.details,
            "policy": expert.policy,
            "check": expert.check,
            "escalate": expert.escalate,
        })
    });
    let load_seconds = start.elapsed().as_secs_f64();

    let limit = Duration::from_secs(args.case_timeout_secs);
    let max_tokens = args.max_tokens_per_step;
    let run = ToolRun {
        limit,
        max_tokens_per_step: max_tokens,
        thinking: args.thinking,
        server_strict: args.server_strict,
        aids: Aids {
            ask_user: args.ask_user,
            auto_retry: args.auto_retry,
            distance_check: args.distance_check,
        },
    };
    let mut case_suite = Suite::Planned;
    let (stage, config, (results, passed)) = match args.command {
        Command::Inference { context } => (
            "inference",
            None,
            inference::run(backend.local()?, &context).await?,
        ),
        Command::Logits => (
            "logits",
            None,
            (inference::dump_logits(backend.local()?).await?, true),
        ),
        Command::Smoke { config } => {
            let cases = cases::load(Suite::Planned)?
                .into_iter()
                .filter(|case| case.smoke)
                .collect();
            (
                "smoke",
                Some(config),
                run_tools(backend, config, cases, &run, expert).await,
            )
        }
        Command::Tools {
            config,
            category,
            suite,
        } => {
            case_suite = suite;
            let cases = cases::load(suite)?
                .into_iter()
                .filter(|case| category.as_ref().is_none_or(|name| *name == case.category))
                .collect::<Vec<_>>();
            anyhow::ensure!(!cases.is_empty(), "no cases in that category");
            (
                "tools",
                Some(config),
                run_tools(backend, config, cases, &run, expert).await,
            )
        }
        Command::Context {
            ref lengths,
            config,
        } => {
            let Backend::Local(model) = backend else {
                bail!("this command needs a local model, not --server");
            };
            let plan = context::Plan {
                lengths,
                max_model_len: args.max_model_len,
                config,
                run: &run,
                expert,
                saved: args.output.with_extension("saved.json"),
            };
            let reload = async || match connect(&args).await? {
                Backend::Local(model) => Ok(Arc::new(model)),
                _ => bail!("expected a local model"),
            };
            (
                "context",
                Some(config),
                context::run(&plan, Arc::new(model), reload).await?,
            )
        }
    };
    let report = json!({
        "stage": stage,
        "config": config.map(|config| format!("{config:?}")),
        "revision": args.revision,
        "model_file": args.file,
        "server": server,
        "server_strict": args.server_strict,
        "delegate": expert_details,
        "cpu": args.cpu,
        "max_model_len": args.max_model_len,
        "case_timeout_secs": args.case_timeout_secs,
        "max_tokens_per_step": max_tokens,
        "kv_tokens": args.kv_tokens,
        "suite": case_suite,
        "thinking": run.thinking,
        "aids": run.aids,
        "load_seconds": load_seconds,
        "passed": passed,
        "results": results,
    });
    std::fs::write(&args.output, serde_json::to_vec_pretty(&report)?)
        .with_context(|| format!("writing {}", args.output.display()))?;
    println!(
        "{} {stage}: {}",
        if passed { "PASSED" } else { "FAILED" },
        args.output.display()
    );
    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases::Fault;
    use crate::remote::stub;

    const REQUEST: &str = "Move forward a bit.";
    const QUESTION: &str = "How far should I go?";

    async fn play(
        core: Vec<Value>,
        policy: Option<Policy>,
        escalate: bool,
    ) -> (Scored, Vec<Value>) {
        let replies = vec![stub::text(QUESTION)];
        play_with(core, replies, policy, None, escalate).await
    }

    async fn play_with(
        core: Vec<Value>,
        replies: Vec<Value>,
        policy: Option<Policy>,
        check: Option<Check>,
        escalate: bool,
    ) -> (Scored, Vec<Value>) {
        let (core_url, _) = stub::serve(core).await;
        let (expert_url, expert_requests) = stub::serve(replies).await;
        let state = SharedState::default();
        let run = ToolRun {
            limit: Duration::from_secs(10),
            max_tokens_per_step: None,
            thinking: true,
            server_strict: false,
            aids: Aids::default(),
        };
        let expert = ExpertSetup {
            server: Server::connect(&expert_url, None, None).await.unwrap(),
            policy,
            check,
            escalate,
        };
        let core = Backend::Remote(Server::connect(&core_url, None, None).await.unwrap());
        let mut runner = runner(core, &state, Config::C, &run, Some(expert));
        let case = Case {
            id: "stub".into(),
            category: "invalid".into(),
            prompt: REQUEST.into(),
            calls: vec![],
            ordered: false,
            fault: None,
            final_contains: vec!["how far".into()],
            smoke: false,
        };
        let row = run_case(&mut runner, &state, &case, run.limit).await;
        let requests = expert_requests.lock().unwrap().clone();
        (row, requests)
    }

    #[tokio::test]
    async fn core_can_choose_to_hand_over() {
        let brief = r#"{"task":"distance missing"}"#;
        let core = vec![stub::calls(&[
            ("get_battery_level", "{}"),
            ("delegate", brief),
            ("move", r#"{"direction":"forward","distance":1}"#),
        ])];
        let (row, requests) = play(core, Some(Policy::Unsure), false).await;
        let handoff = row.observed.handoff.as_ref().unwrap();
        assert_eq!(handoff.reason, Reason::Chosen);
        assert_eq!(handoff.brief.as_deref(), Some("distance missing"));
        let ran = &row.observed.executions;
        assert_eq!(ran.len(), 1, "nothing may run after the handover");
        assert!(!ran[0].by_expert);
        let messages = requests[0]["messages"].as_array().unwrap();
        let prompt = messages[1]["content"].as_str().unwrap();
        assert!(prompt.starts_with(REQUEST));
        assert!(
            prompt.contains("distance missing") && prompt.contains("get_battery_level {} returned")
        );
        let tools = requests[0]["tools"].to_string();
        assert!(
            !tools.contains("delegate"),
            "the expert must not delegate back"
        );
    }

    #[tokio::test]
    async fn checked_calls_run_only_once_approved() {
        let steps = || {
            vec![
                stub::calls(&[
                    ("get_battery_level", "{}"),
                    ("move", r#"{"direction":"forward","distance":1}"#),
                ]),
                stub::text("Done."),
            ]
        };
        let approve = || stub::text("The request asks for this.\nAPPROVE");
        let risky = Some(Check::Risky);
        let (row, _) = play_with(steps(), vec![approve()], None, risky, false).await;
        assert_eq!(row.observed.executions.len(), 2);
        assert_eq!(row.observed.checks.len(), 1);
        assert!(row.observed.handoff.is_none());
        let all = Some(Check::All);
        let (row, _) = play_with(steps(), vec![approve(), approve()], None, all, false).await;
        assert_eq!(row.observed.checks.len(), 2);

        for verdict in ["REJECT: no distance", "I would not APPROVE this", ""] {
            let replies = vec![stub::text(verdict), stub::text(QUESTION)];
            let (row, requests) = play_with(steps(), replies, None, risky, false).await;
            let handoff = row.observed.handoff.as_ref().unwrap();
            assert_eq!(handoff.reason, Reason::Refused, "{verdict}");
            assert_eq!(row.observed.executions.len(), 1, "the refused move ran");
            assert!(!row.observed.checks[0].approved);
            let review = requests[0]["messages"][1]["content"].as_str().unwrap();
            assert!(review.contains(REQUEST) && review.contains("battery_percent"));
            assert!(requests[0].get("tools").is_none());
        }
    }

    #[tokio::test]
    async fn the_check_sees_why_an_earlier_call_failed() {
        let move_by = |distance| json!({"direction": "left", "distance": distance}).to_string();
        let (first, second) = (move_by(4), move_by(1));
        let (core_url, _) = stub::serve(vec![
            stub::calls(&[("move", &first)]),
            stub::calls(&[("move", &second)]),
            stub::text("Done."),
        ])
        .await;
        let approve = || stub::text("APPROVE");
        let (expert_url, reviews) = stub::serve(vec![approve(), approve()]).await;
        let state = SharedState::default();
        state.lock().unwrap().fault = Some(Fault {
            tool: "move".into(),
            error: "blocked, use 1 metre".into(),
            times: 1,
        });
        let run = ToolRun {
            limit: Duration::from_secs(10),
            max_tokens_per_step: None,
            thinking: true,
            server_strict: false,
            aids: Aids::default(),
        };
        let expert = ExpertSetup {
            server: Server::connect(&expert_url, None, None).await.unwrap(),
            policy: None,
            check: Some(Check::Risky),
            escalate: false,
        };
        let core = Backend::Remote(Server::connect(&core_url, None, None).await.unwrap());
        let mut runner = runner(core, &state, Config::C, &run, Some(expert));
        let mut observed = Observed::default();
        runner.run(REQUEST, &mut observed).await.unwrap();
        let reviews = reviews.lock().unwrap();
        let second = reviews[1]["messages"][1]["content"].as_str().unwrap();
        assert!(
            second.contains(r#"failed: "blocked, use 1 metre""#),
            "{second}"
        );
    }

    #[tokio::test]
    async fn a_move_without_a_distance_is_refused_before_the_expert_sees_it() {
        let (core_url, _) = stub::serve(vec![
            stub::calls(&[("move", r#"{"direction":"forward","distance":1}"#)]),
            stub::text(QUESTION),
        ])
        .await;
        let (expert_url, expert_requests) = stub::serve(vec![]).await;
        let state = SharedState::default();
        state.lock().unwrap().request = REQUEST.into();
        let run = ToolRun {
            limit: Duration::from_secs(10),
            max_tokens_per_step: None,
            thinking: true,
            server_strict: false,
            aids: Aids {
                distance_check: true,
                ..Default::default()
            },
        };
        let expert = ExpertSetup {
            server: Server::connect(&expert_url, None, None).await.unwrap(),
            policy: None,
            check: Some(Check::Risky),
            escalate: false,
        };
        let core = Backend::Remote(Server::connect(&core_url, None, None).await.unwrap());
        let mut runner = runner(core, &state, Config::C, &run, Some(expert));
        let mut observed = Observed::default();
        runner.run(REQUEST, &mut observed).await.unwrap();
        assert!(observed.emitted[0].result.is_err());
        assert!(observed.finished && observed.checks.is_empty());
        assert!(state.lock().unwrap().executions.is_empty());
        assert!(expert_requests.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn trouble_escalates_only_when_enabled() {
        let rejected = || {
            vec![
                stub::calls(&[("move", r#"{"direction":"forward","distance":50}"#)]),
                stub::text("I cannot do that."),
            ]
        };
        let (row, requests) = play(rejected(), None, true).await;
        assert_eq!(
            row.observed.handoff.as_ref().unwrap().reason,
            Reason::RejectedCall
        );
        assert!(row.score.completed);
        assert_eq!(requests.len(), 1);
        let (row, requests) = play(rejected(), None, false).await;
        assert!(row.observed.handoff.is_none() && requests.is_empty());
        let (row, _) = play(vec![stub::text("How far?")], None, true).await;
        assert!(row.observed.handoff.is_none() && row.score.completed);
    }
}
