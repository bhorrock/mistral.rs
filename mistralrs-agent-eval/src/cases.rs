//! Evaluation cases, embedded so a run always records a matching case set.
use anyhow::Result;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;

const PLANNED: &str = include_str!("../cases/tool_calling.json");
const HELD_OUT: &str = include_str!("../cases/held_out.json");

#[derive(Clone, Copy, Debug, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Suite {
    /// The 120 planned cases.
    Planned,
    /// Fresh wording for checking that a change was not fitted to the planned cases.
    HeldOut,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ExpectedCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Fault {
    pub tool: String,
    pub error: String,
    pub times: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub id: String,
    pub category: String,
    pub prompt: String,
    /// Successful calls the case requires. Empty means nothing may run.
    pub calls: Vec<ExpectedCall>,
    #[serde(default)]
    pub ordered: bool,
    #[serde(default)]
    pub fault: Option<Fault>,
    /// The reply must contain each entry; `a|b` accepts either.
    #[serde(default)]
    pub final_contains: Vec<String>,
    #[serde(default)]
    pub smoke: bool,
}

pub fn load(suite: Suite) -> Result<Vec<Case>> {
    Ok(serde_json::from_str(match suite {
        Suite::Planned => PLANNED,
        Suite::HeldOut => HELD_OUT,
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{schema_error, schema_for};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn suite_matches_the_planned_mix() {
        let mut cases = load(Suite::Planned).unwrap();
        let mut counts = BTreeMap::new();
        for case in &cases {
            *counts.entry(case.category.as_str()).or_insert(0) += 1;
        }
        let planned = BTreeMap::from([
            ("single_tool", 20),
            ("arguments", 30),
            ("parallel", 10),
            ("sequential", 15),
            ("no_tool", 15),
            ("invalid", 20),
            ("error_recovery", 10),
        ]);
        assert_eq!(counts, planned);
        cases.extend(load(Suite::HeldOut).unwrap());
        let ids = cases.iter().map(|c| &c.id).collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), cases.len());
        let prompts = cases.iter().map(|c| &c.prompt).collect::<BTreeSet<_>>();
        assert_eq!(prompts.len(), cases.len());
    }

    #[test]
    fn expected_calls_satisfy_their_schemas() {
        let planned = load(Suite::Planned).unwrap();
        for case in planned.into_iter().chain(load(Suite::HeldOut).unwrap()) {
            for call in &case.calls {
                let schema = schema_for(&call.name).expect("known tool");
                let has_alternatives = call.arguments.to_string().contains("$any");
                let error = schema_error(&schema, &call.arguments);
                assert_eq!(error.is_some(), has_alternatives, "{}", case.id);
            }
            if let Some(fault) = &case.fault {
                assert!(
                    case.calls.iter().any(|c| c.name == fault.tool),
                    "{}",
                    case.id
                );
            }
        }
    }

    #[test]
    fn smoke_cases_cover_every_tool() {
        let covered = load(Suite::Planned)
            .unwrap()
            .into_iter()
            .filter(|case| case.smoke)
            .flat_map(|case| case.calls.into_iter().map(|call| call.name))
            .collect::<BTreeSet<_>>();
        assert_eq!(covered.len(), crate::tools::schemas().len());
    }
}
