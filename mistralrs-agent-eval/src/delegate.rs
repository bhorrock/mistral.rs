//! A small core model that can hand a request to a stronger model on a server.
use clap::ValueEnum;
use mistralrs::{CalledFunction, Function, Tool, ToolCallbackType, ToolType};
use serde::Serialize;
use serde_json::json;
use std::fmt::Write;
use std::sync::Arc;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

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

/// The call never returns: the caller drops the core's turn once the brief arrives.
pub fn tool(strict: Option<bool>) -> ((Tool, ToolCallbackType), UnboundedReceiver<String>) {
    let (sender, receiver) = unbounded_channel();
    let tool = Tool {
        tp: ToolType::Function,
        function: Function {
            name: DELEGATE.to_owned(),
            description: Some(DESCRIPTION.to_owned()),
            parameters: serde_json::from_value(delegate_schema()).expect("object schema"),
            strict,
        },
    };
    let callback = move |call: CalledFunction| {
        let sender = sender.clone();
        let brief = serde_json::from_str::<serde_json::Value>(&call.arguments)
            .ok()
            .and_then(|arguments| Some(arguments["task"].as_str()?.to_owned()))
            .unwrap_or_default();
        let wait: std::pin::Pin<Box<dyn std::future::Future<Output = _> + Send>> =
            Box::pin(async move {
                sender.send(brief)?;
                std::future::pending().await
            });
        wait
    };
    (
        (tool, ToolCallbackType::Async(Arc::new(callback))),
        receiver,
    )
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
    if done.is_empty() {
        prompt.push_str(" Nothing has been done yet.");
    } else {
        prompt.push_str(" Tool calls already made, do not repeat the ones that worked:");
        for call in done {
            let outcome = if call.faulted { "failed" } else { "worked" };
            write!(prompt, " {} {} {outcome};", call.name, call.arguments).unwrap();
        }
    }
    prompt.push(']');
    prompt
}
