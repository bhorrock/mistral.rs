//! A small core model that can hand a request to a stronger model on a server.
use anyhow::Result;
use clap::ValueEnum;
use mistralrs::{CalledFunction, Function, Tool, ToolCallbackType, ToolType};
use serde::Serialize;
use serde_json::{json, Value};
use std::fmt::Write;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

use crate::remote::RemoteAgent;
use crate::score::Observed;
use crate::tools::{delegate_schema, Execution, DELEGATE};

const DESCRIPTION: &str = "Hand the whole request to a stronger assistant that has the same tools \
and finishes the job, including asking the user. Say what is needed or unclear.";

/// How strongly the core is told to delegate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    /// Delegate what is unclear, impossible or has several parts.
    Unsure,
    /// Keep only requests that name one complete action.
    Eager,
}

impl Policy {
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Unsure => {
                " A stronger assistant is available through delegate. If a request is unclear, \
                 leaves out a value, asks for something no tool allows, or has several parts, call \
                 delegate before any other tool instead of asking or guessing."
            }
            Self::Eager => {
                " A stronger assistant is available through delegate. Handle a request yourself \
                 only if it names exactly one tool action and gives every value that tool needs. \
                 For every other request, call delegate before any other tool."
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    Chosen,
    /// The expert refused a planned call.
    Refused,
    RejectedCall,
    FailedCall,
    CutOff,
    Unfinished,
}

#[derive(Clone, Debug, Serialize)]
pub struct Handoff {
    pub reason: Reason,
    pub brief: Option<String>,
    /// What the core did first. A local core that chose to delegate leaves only its executions.
    pub core: Box<Observed>,
}

pub struct Expert {
    pub agent: RemoteAgent,
    /// Hand over when the core's own attempt visibly went wrong.
    pub escalate: bool,
}

/// Which of the core's calls the expert must approve before they run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Check {
    /// Calls that move the robot or store something.
    Risky,
    All,
}

impl Check {
    fn covers(self, name: &str) -> bool {
        self == Self::All || matches!(name, "move" | "set_pose" | "remember")
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Verdict {
    pub name: String,
    pub arguments: String,
    pub approved: bool,
    pub reply: String,
    pub seconds: f64,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

/// What the core's tools ask of the runner while the core waits.
pub enum Event {
    HandOver(String),
    Review(CalledFunction, oneshot::Sender<()>),
}

type Wait = Pin<Box<dyn Future<Output = Result<String>> + Send>>;

/// The call never returns: the caller drops the core's turn once the brief arrives.
pub fn tool(strict: Option<bool>, events: UnboundedSender<Event>) -> (Tool, ToolCallbackType) {
    let tool = Tool {
        tp: ToolType::Function,
        function: Function {
            name: DELEGATE.to_owned(),
            description: Some(DESCRIPTION.to_owned()),
            parameters: serde_json::from_value(delegate_schema()).expect("object schema"),
            strict,
        },
    };
    let callback = move |call: CalledFunction| -> Wait {
        let events = events.clone();
        let brief = serde_json::from_str::<Value>(&call.arguments)
            .ok()
            .and_then(|arguments| Some(arguments["task"].as_str()?.to_owned()))
            .unwrap_or_default();
        Box::pin(async move {
            events.send(Event::HandOver(brief))?;
            std::future::pending().await
        })
    };
    (tool, ToolCallbackType::Async(Arc::new(callback)))
}

/// Hold covered calls until the runner approves them; a refused call never runs.
pub fn checked(
    tools: Vec<(Tool, ToolCallbackType)>,
    check: Check,
    events: &UnboundedSender<Event>,
) -> Vec<(Tool, ToolCallbackType)> {
    tools
        .into_iter()
        .map(|(tool, callback)| match callback {
            ToolCallbackType::Sync(run) if check.covers(&tool.function.name) => {
                let events = events.clone();
                let callback = move |call: CalledFunction| -> Wait {
                    let (events, run) = (events.clone(), Arc::clone(&run));
                    Box::pin(async move {
                        let (approve, approved) = oneshot::channel();
                        events.send(Event::Review(call.clone(), approve))?;
                        approved.await?;
                        run(&call, &Default::default())
                    })
                };
                (tool, ToolCallbackType::Async(Arc::new(callback)))
            }
            callback => (tool, callback),
        })
        .collect()
}

const REVIEW_PROMPT: &str = "You check one planned tool call of a small robot assistant before it \
runs. Approve it only if the user's request calls for this call, now, with these values. Reject it \
if a value was guessed, changed or mixed up, if the request is unclear or the tools cannot do what \
it asks, or if the call is not needed. A correct step of a longer request is fine. Finish with one \
last line: APPROVE, or REJECT: and a short reason.";

impl Expert {
    pub async fn review(
        &self,
        conversation: &[Value],
        request: &str,
        call: &CalledFunction,
        done: &[Execution],
    ) -> Result<Verdict> {
        let start = Instant::now();
        let tools = self.agent.definitions();
        let earlier = if conversation.is_empty() {
            String::new()
        } else {
            format!(
                "Conversation before the request: {}\n\n",
                json!(conversation)
            )
        };
        let question = format!(
            "{earlier}User's request: {request}\n\nTools: {}\n\n{}\n\nPlanned call: {} {}",
            json!(tools),
            history(done),
            call.name,
            call.arguments
        );
        let answer = self.agent.ask(REVIEW_PROMPT, &question).await?;
        let reply = answer.text;
        let last = reply.trim().lines().last().unwrap_or_default();
        Ok(Verdict {
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            // Anything but a clear approval counts as a refusal.
            approved: last.trim_matches(['*', '.', ' ']) == "APPROVE",
            reply,
            seconds: start.elapsed().as_secs_f64(),
            prompt_tokens: answer.prompt_tokens,
            completion_tokens: answer.completion_tokens,
        })
    }
}

fn history(done: &[Execution]) -> String {
    if done.is_empty() {
        return "Nothing has been done yet.".to_owned();
    }
    let mut text = "Tool calls already made, do not repeat the ones that worked:".to_owned();
    for call in done {
        let outcome = match (&call.result, &call.error) {
            (Some(result), _) => format!("returned {result}"),
            (None, Some(error)) => format!("failed: {}", json!(error)),
            (None, None) => "failed".to_owned(),
        };
        write!(text, " {} {} {outcome};", call.name, call.arguments).unwrap();
    }
    text
}

/// Signs of trouble a program can see without judging the answer.
pub fn trouble(core: &Observed) -> Option<Reason> {
    if core.truncated {
        Some(Reason::CutOff)
    } else if !core.finished {
        Some(Reason::Unfinished)
    } else if core.emitted.iter().any(|call| call.schema_error.is_some()) {
        Some(Reason::RejectedCall)
    } else if core.emitted.last().is_some_and(|call| call.result.is_err()) {
        Some(Reason::FailedCall)
    } else {
        None
    }
}

/// The expert always gets the user's own words, so a poor brief cannot lose the request.
pub fn expert_prompt(request: &str, brief: Option<&str>, done: &[Execution]) -> String {
    let mut prompt = format!("{request}\n\n[Handed over by a smaller assistant.");
    if let Some(brief) = brief.filter(|brief| !brief.trim().is_empty()) {
        write!(prompt, " Its note, which may be wrong: {}", json!(brief)).unwrap();
    }
    write!(prompt, " {}", history(done)).unwrap();
    prompt.push(']');
    prompt
}
