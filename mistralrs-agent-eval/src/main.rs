//! Staged evaluation of a local GGUF model through the public agent API.
use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use mistralrs::{
    Agent, AgentBuilder, GgufModelBuilder, MemoryGoal, Model, RequestBuilder, TextMessageRole,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedReceiver;

mod cases;
mod delegate;
mod inference;
mod remote;
mod score;
mod sort;
mod tools;

use cases::{Case, Suite};
use delegate::{Expert, Handoff, Policy, Reason};
use remote::{RemoteAgent, Server};
use score::{Observed, Scored};
use sort::{SortMode, Sorted};
use tools::{Aids, MockState, SharedState};

const MAX_ITERATIONS: usize = 8;
const EXPERT_MAX_TOKENS: usize = 4096;
const SYSTEM_PROMPT: &str = "You control a small robot through the provided tools. \
Call a tool only when the request needs one. Never guess a missing value: if a required value is \
missing, ambiguous or not allowed by the tool, ask the user instead of calling it. \
If a tool returns an error, follow the advice in the error. \
When the work is done, answer in one short sentence that includes any values the tools returned.";

const ASK_USER_PROMPT: &str = " To ask the user something, call ask_user.";
const PLAIN_ANSWERS_PROMPT: &str =
    " Answer ordinary questions from your own knowledge, without tools.";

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
    /// Tell the model to answer ordinary questions from its own knowledge.
    #[arg(long)]
    plain_answers: bool,
    /// Refuse movement unless the user's request gives a distance.
    #[arg(long)]
    distance_check: bool,
    /// First ask the model, without tools, whether a request needs the robot; if not, answer it without tools.
    #[arg(long, value_enum)]
    sort: Option<SortMode>,
    #[command(subcommand)]
    command: Command,
}

enum Core {
    Local(Box<Agent>),
    Remote(Box<RemoteAgent>),
}

impl Core {
    async fn run(&self, prompt: &str, observed: &mut Observed) -> Result<()> {
        match self {
            Self::Local(agent) => {
                *observed = Observed::from_response(&agent.run(prompt).await?);
                Ok(())
            }
            Self::Remote(agent) => agent.run(prompt, observed).await,
        }
    }

    /// One reply with no tools attached.
    async fn ask(
        &self,
        system_prompt: &str,
        prompt: &str,
        thinking: bool,
        observed: &mut Observed,
    ) -> Result<()> {
        let agent = match self {
            Self::Local(agent) => agent,
            Self::Remote(agent) => {
                return agent.ask(system_prompt, prompt, thinking, observed).await;
            }
        };
        let mut request = RequestBuilder::new()
            .enable_thinking(thinking)
            .add_message(TextMessageRole::System, system_prompt)
            .add_message(TextMessageRole::User, prompt);
        if let Some(max_tokens) = agent.config().max_tokens_per_step {
            request = request.set_sampler_max_len(max_tokens);
        }
        let response = agent.model().send_chat_request(request).await?;
        let choice = response.choices.first().context("no choices in response")?;
        observed.record_reply(
            choice.message.content.clone(),
            choice.message.reasoning_content.clone(),
            &choice.finish_reason,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        );
        observed.iterations += 1;
        observed.finish(choice.message.content.clone());
        Ok(())
    }
}

struct Runner {
    core: Core,
    state: SharedState,
    expert: Option<Expert>,
    /// Briefs from the core's delegate tool, when it has one.
    briefs: Option<UnboundedReceiver<String>>,
    sort: Option<SortMode>,
    thinking: bool,
}

impl Runner {
    async fn run(&mut self, prompt: &str, observed: &mut Observed) -> Result<()> {
        let Some(mode) = self.sort else {
            return self.run_with_tools(prompt, observed).await;
        };
        let start = Instant::now();
        let mut sorter = Observed::default();
        self.core
            .ask(
                sort::SORT_PROMPT,
                prompt,
                mode == SortMode::Thinking,
                &mut sorter,
            )
            .await?;
        let sorted = Sorted::new(sorter, start.elapsed().as_secs_f64());
        let outcome = if sorted.chat {
            self.core
                .ask(sort::CHAT_PROMPT, prompt, self.thinking, observed)
                .await
        } else {
            self.run_with_tools(prompt, observed).await
        };
        observed.sorted = Some(sorted);
        outcome
    }

    async fn run_with_tools(&mut self, prompt: &str, observed: &mut Observed) -> Result<()> {
        let start = Instant::now();
        let chosen = match &mut self.briefs {
            None => {
                self.core.run(prompt, observed).await?;
                None
            }
            Some(briefs) => tokio::select! {
                brief = briefs.recv() => brief,
                outcome = self.core.run(prompt, observed) => {
                    outcome?;
                    None
                }
            },
        };
        let Some(expert) = &self.expert else {
            return Ok(());
        };
        let reason = match (&chosen, expert.escalate) {
            (Some(_), _) => Reason::Chosen,
            (None, true) => match delegate::trouble(observed) {
                Some(reason) => reason,
                None => return Ok(()),
            },
            (None, false) => return Ok(()),
        };
        let mut core = std::mem::take(observed);
        core.seconds = start.elapsed().as_secs_f64();
        core.executions = {
            let mut state = self.state.lock().unwrap();
            state.expert_active = true;
            state.executions.clone()
        };
        let request = delegate::expert_prompt(prompt, chosen.as_deref(), &core.executions);
        observed.handoff = Some(Handoff {
            reason,
            brief: chosen,
            core: Box::new(core),
        });
        expert.agent.run(&request, observed).await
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
    Remote(Server),
}

impl Backend {
    fn local(&self) -> Result<&Model> {
        match self {
            Self::Local(model) => Ok(model),
            Self::Remote(_) => bail!("this command needs a local model, not --server"),
        }
    }
}

struct ExpertSetup {
    server: Server,
    policy: Option<Policy>,
    escalate: bool,
}

struct ToolRun {
    limit: Duration,
    max_tokens_per_step: Option<usize>,
    thinking: bool,
    server_strict: bool,
    aids: Aids,
    sort: Option<SortMode>,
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
    if run.aids.plain_answers {
        system_prompt.push_str(PLAIN_ANSWERS_PROMPT);
    }
    let mut tools = tools::register(state, config.strict(), run.aids);
    let mut briefs = None;
    let expert = expert.map(|setup| {
        let agent = RemoteAgent {
            server: setup.server,
            system_prompt: system_prompt.clone(),
            tools: tools.clone(),
            thinking: true,
            server_strict: run.server_strict,
            max_iterations: MAX_ITERATIONS,
            max_tokens_per_step: Some(EXPERT_MAX_TOKENS),
        };
        if let Some(policy) = setup.policy {
            let (tool, receiver) = delegate::tool(config.strict());
            tools.push(tool);
            system_prompt.push_str(policy.prompt());
            briefs = Some(receiver);
        }
        Expert {
            agent,
            escalate: setup.escalate,
        }
    });
    let core = match backend {
        Backend::Remote(server) => Core::Remote(Box::new(RemoteAgent {
            server,
            system_prompt,
            tools,
            thinking: run.thinking,
            server_strict: run.server_strict,
            max_iterations: MAX_ITERATIONS,
            max_tokens_per_step: run.max_tokens_per_step,
        })),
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
        briefs,
        sort: run.sort,
        thinking: run.thinking,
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
        Backend::Local(_) => Value::Null,
        Backend::Remote(server) => server.details.clone(),
    };
    let expert = match &args.delegate_server {
        Some(url) => {
            anyhow::ensure!(
                args.escalate || args.delegate_policy.is_some(),
                "--delegate-server needs --delegate-policy, --escalate or both"
            );
            Some(ExpertSetup {
                server: Server::connect(url, args.delegate_model.clone(), None).await?,
                policy: args.delegate_policy,
                escalate: args.escalate,
            })
        }
        None => None,
    };
    let expert_details = expert.as_ref().map(|expert| {
        json!({
            "server": expert.server.details,
            "policy": expert.policy,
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
            plain_answers: args.plain_answers,
            distance_check: args.distance_check,
        },
        sort: args.sort,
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
        "sort": run.sort,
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
    use crate::remote::stub;

    const REQUEST: &str = "Move forward a bit.";

    async fn play(
        core: Vec<Value>,
        policy: Option<Policy>,
        escalate: bool,
    ) -> (Scored, Vec<Value>) {
        let (core_url, _) = stub::serve(core).await;
        let (expert_url, expert_requests) =
            stub::serve(vec![stub::text("How far should I go?")]).await;
        let state = SharedState::default();
        let run = ToolRun {
            limit: Duration::from_secs(10),
            max_tokens_per_step: None,
            thinking: true,
            server_strict: false,
            aids: Aids::default(),
            sort: None,
        };
        let expert = ExpertSetup {
            server: Server::connect(&expert_url, None, None).await.unwrap(),
            policy,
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
            prompt.contains("distance missing") && prompt.contains("get_battery_level {} worked")
        );
        let tools = requests[0]["tools"].to_string();
        assert!(
            !tools.contains("delegate"),
            "the expert must not delegate back"
        );
    }

    #[tokio::test]
    async fn sorting_hides_the_tools_from_ordinary_questions_only() {
        let answer = || stub::text("Ducks say how far.");
        for (verdict, chat) in [("CHAT", true), ("ROBOT", false), ("CHAT or ROBOT?", false)] {
            let (url, requests) = stub::serve(vec![stub::text(verdict), answer()]).await;
            let state = SharedState::default();
            let run = ToolRun {
                limit: Duration::from_secs(10),
                max_tokens_per_step: None,
                thinking: true,
                server_strict: false,
                aids: Aids::default(),
                sort: Some(SortMode::Quick),
            };
            let core = Backend::Remote(Server::connect(&url, None, None).await.unwrap());
            let mut runner = runner(core, &state, Config::C, &run, None);
            let mut observed = Observed::default();
            runner.run(REQUEST, &mut observed).await.unwrap();
            assert_eq!(observed.sorted.as_ref().unwrap().chat, chat, "{verdict}");
            assert!(observed.finished);
            assert_eq!(observed.iterations, 1);
            let requests = requests.lock().unwrap();
            assert!(requests[0]["tools"].is_null());
            assert_eq!(requests[1]["tools"].is_null(), chat, "{verdict}");
        }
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
