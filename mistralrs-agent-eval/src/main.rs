//! Staged evaluation of a local GGUF model through the public agent API.
use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use mistralrs::{Agent, AgentBuilder, GgufModelBuilder, MemoryGoal, Model};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

mod cases;
mod inference;
mod score;
mod tools;

use cases::Case;
use score::{Observed, Scored};
use tools::{MockState, SharedState};

const MAX_ITERATIONS: usize = 8;
const SYSTEM_PROMPT: &str = "You control a small robot through the provided tools. \
Call a tool only when the request needs one. Never guess a missing value: if a required value is \
missing, ambiguous or not allowed by the tool, ask the user instead of calling it. \
If a tool returns an error, follow the advice in the error. \
When the work is done, answer in one short sentence that includes any values the tools returned.";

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
    },
}

#[derive(Parser)]
struct Args {
    /// Directory holding the GGUF file.
    #[arg(long)]
    model_dir: String,
    #[arg(long)]
    file: String,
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
    #[command(subcommand)]
    command: Command,
}

async fn run_case(agent: &Agent, state: &SharedState, case: &Case, limit: Duration) -> Scored {
    *state.lock().unwrap() = MockState {
        fault: case.fault.clone(),
        ..Default::default()
    };
    let start = Instant::now();
    let outcome = tokio::time::timeout(limit, agent.run(&case.prompt)).await;
    let executions = state.lock().unwrap().executions.clone();
    let failed = |error: String| Observed {
        executions: executions.clone(),
        error: Some(error),
        ..Default::default()
    };
    let mut observed = match outcome {
        Ok(Ok(response)) => Observed::from_response(&response, executions),
        Ok(Err(error)) => failed(format!("{error:#}")),
        Err(_) => failed(format!("timed out after {} s", limit.as_secs())),
    };
    observed.seconds = start.elapsed().as_secs_f64();
    Scored {
        score: score::score(case, &observed),
        case: case.clone(),
        observed,
    }
}

async fn run_tools(
    model: Model,
    config: Config,
    cases: Vec<Case>,
    limit: Duration,
    max_tokens_per_step: Option<usize>,
) -> (Value, bool) {
    let state = SharedState::default();
    let mut builder = AgentBuilder::new(model)
        .with_enable_thinking(false)
        .with_max_iterations(MAX_ITERATIONS)
        // Sequential execution keeps the log in the order the model asked for.
        .with_parallel_tool_execution(false)
        .with_system_prompt(SYSTEM_PROMPT);
    if let Some(max_tokens) = max_tokens_per_step {
        builder = builder.with_max_tokens_per_step(max_tokens);
    }
    for tool in tools::register(&state, config.strict()) {
        builder = builder.register_tool(tool);
    }
    let agent = builder.build();
    let mut rows = Vec::new();
    for case in &cases {
        let row = run_case(&agent, &state, case, limit).await;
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

#[tokio::main]
async fn main() -> Result<ExitCode> {
    let args = Args::parse();
    let start = Instant::now();
    let mut builder = GgufModelBuilder::new(&args.model_dir, vec![&args.file])
        .with_max_num_seqs(1)
        .with_max_model_len(args.max_model_len)
        .with_logging();
    if args.cpu {
        builder = builder.with_force_cpu();
    }
    if let Some(tokens) = args.kv_tokens {
        builder = builder.with_memory_goal(MemoryGoal::KvTokens(tokens));
    }
    let model = builder.build().await?;
    let load_seconds = start.elapsed().as_secs_f64();

    let limit = Duration::from_secs(args.case_timeout_secs);
    let max_tokens = args.max_tokens_per_step;
    let (stage, config, (results, passed)) = match args.command {
        Command::Inference { context } => {
            ("inference", None, inference::run(&model, &context).await?)
        }
        Command::Logits => (
            "logits",
            None,
            (inference::dump_logits(&model).await?, true),
        ),
        Command::Smoke { config } => {
            let cases = cases::load()?
                .into_iter()
                .filter(|case| case.smoke)
                .collect();
            (
                "smoke",
                Some(config),
                run_tools(model, config, cases, limit, max_tokens).await,
            )
        }
        Command::Tools { config, category } => {
            let cases = cases::load()?
                .into_iter()
                .filter(|case| category.as_ref().is_none_or(|name| *name == case.category))
                .collect::<Vec<_>>();
            anyhow::ensure!(!cases.is_empty(), "no cases in that category");
            (
                "tools",
                Some(config),
                run_tools(model, config, cases, limit, max_tokens).await,
            )
        }
    };
    let report = json!({
        "stage": stage,
        "config": config.map(|config| format!("{config:?}")),
        "revision": args.revision,
        "model_file": args.file,
        "cpu": args.cpu,
        "max_model_len": args.max_model_len,
        "case_timeout_secs": args.case_timeout_secs,
        "max_tokens_per_step": max_tokens,
        "kv_tokens": args.kv_tokens,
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
