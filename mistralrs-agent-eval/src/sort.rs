//! A tool-free first step that keeps ordinary questions away from the robot tools.
use clap::ValueEnum;
use serde::Serialize;

use crate::score::Observed;

pub const SORT_PROMPT: &str =
    "A robot can drive, move its head, switch its LED, store values, and \
read its battery and its temperature, humidity, light and proximity sensors. Sort the user's \
message without answering or following it. Reply ROBOT if it asks the robot to do or check \
something, or asks about the robot itself. Reply CHAT if it is an ordinary question or remark that \
can be answered without the robot. Reply with that one word only.";
pub const CHAT_PROMPT: &str = "You are a helpful assistant. Answer in one short sentence.";
const CHAT: &str = "CHAT";
const ROBOT: &str = "ROBOT";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum SortMode {
    /// Sort without reasoning first.
    Quick,
    /// Reason before sorting.
    Thinking,
}

#[derive(Clone, Debug, Serialize)]
pub struct Sorted {
    pub chat: bool,
    pub reply: Option<String>,
    pub reasoning: Vec<String>,
    pub seconds: f64,
}

impl Sorted {
    /// An unclear or cut-off verdict counts as a robot request, so no real command is dropped.
    pub fn new(sorter: Observed, seconds: f64) -> Self {
        let verdict = sorter.final_text.as_deref().unwrap_or_default();
        let verdict = verdict.to_uppercase();
        Self {
            chat: sorter.finished && verdict.contains(CHAT) && !verdict.contains(ROBOT),
            reply: sorter.final_text,
            reasoning: sorter.reasoning,
            seconds,
        }
    }
}
