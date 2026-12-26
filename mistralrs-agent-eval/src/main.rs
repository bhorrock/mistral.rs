//! Staged evaluation of a local GGUF model through the public agent API.
use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use mistralrs::{Agent, AgentBuilder, GgufModelBuilder, MemoryGoal, Model};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

mod cases;
mod inference;
mod remote;
mod score;
mod tools;

use cases::{Case, Suite};
use remote::{RemoteAgent, Server};
use score::{Observed, Scored};
use tools::{Aids, MockState, SharedState};

const MAX_ITERATIONS: usize = 8;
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
    #[command(subcommand)]
    command: Command,
}

enum Runner {
    Local(Box<Agent>),
    Remote(Box<RemoteAgent>),
}

impl Runner {
    async fn run(&self, prompt: &str, observed: &mut Observed) -> Result<()> {
        match self {
            Self::Local(agent) => {
                *observed = Observed::from_response(&agent.run(prompt).await?);
                Ok(())
            }
            Self::Remote(agent) => agent.run(prompt, observed).await,
        }
    }
}

async fn run_case(runner: &Runner, state: &SharedState, case: &Case, limit: Duration) -> Scored {
    *state.lock().unwrap() = MockState {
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

struct ToolRun {
    limit: Duration,
    max_tokens_per_step: Option<usize>,
    thinking: bool,
    server_strict: bool,
    aids: Aids,
}

fn runner(backend: Backend, state: &SharedState, config: Config, run: &ToolRun) -> Runner {
    let mut system_prompt = SYSTEM_PROMPT.to_owned();
    if run.aids.ask_user {
        system_prompt.push_str(ASK_USER_PROMPT);
    }
    let tools = tools::register(state, config.strict(), run.aids);
    let model = match backend {
        Backend::Local(model) => model,
        Backend::Remote(server) => {
            return Runner::Remote(Box::new(RemoteAgent {
                server,
                system_prompt,
                tools,
                thinking: run.thinking,
                server_strict: run.server_strict,
                max_iterations: MAX_ITERATIONS,
                max_tokens_per_step: run.max_tokens_per_step,
            }))
        }
    };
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
    Runner::Local(Box::new(builder.build()))
}

async fn run_tools(
    backend: Backend,
    config: Config,
    cases: Vec<Case>,
    run: &ToolRun,
) -> (Value, bool) {
    let state = SharedState::default();
    let runner = runner(backend, &state, config, run);
    let mut rows = Vec::new();
    for case in &cases {
        let row = run_case(&runner, &state, case, run.limit).await;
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
                run_tools(backend, config, cases, &run).await,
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
                run_tools(backend, config, cases, &run).await,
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
