//! Scoring that keeps syntax, schema validity and meaning separate.
use mistralrs::{AgentResponse, AgentStopReason, CalledFunction};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

use crate::cases::{Case, ExpectedCall};
use crate::delegate::{Handoff, Verdict};
use crate::tools::{schema_error, schema_for, Execution, ASK_USER};

pub const SEMANTIC_TARGET: f64 = 0.9;
const NUMBER_TOLERANCE: f64 = 1e-6;
// The only category where asking the user is the right move rather than an extra call.
const ASKING_EXPECTED: &str = "invalid";
const LENGTH_LIMIT: &str = "length";
const ANY_OF: &str = "$any";
const MARKUP: [&str; 4] = ["<function", "</function>", "<param", "</param>"];

#[derive(Clone, Debug, Serialize)]
pub struct Emitted {
    pub step: usize,
    pub name: String,
    pub raw_arguments: String,
    pub schema_error: Option<String>,
    pub result: Result<String, String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepUsage {
    pub prompt_tokens: usize,
    /// Prompt tokens reused from an earlier request.
    pub cached_tokens: usize,
}

/// What a run did, reduced to plain data so scoring needs no model.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Observed {
    pub emitted: Vec<Emitted>,
    pub executions: Vec<Execution>,
    pub texts: Vec<String>,
    pub reasoning: Vec<String>,
    pub final_text: Option<String>,
    pub finished: bool,
    /// A reply hit the token limit, so it was probably repeating itself.
    pub truncated: bool,
    pub iterations: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Per step; only the server and conversation loops fill it.
    pub usage: Vec<StepUsage>,
    pub seconds: f64,
    pub error: Option<String>,
    pub handoff: Option<Handoff>,
    /// Planned calls the stronger model was asked to approve.
    pub checks: Vec<Verdict>,
}

impl Observed {
    pub fn from_response(response: &AgentResponse) -> Self {
        let mut observed = Self {
            final_text: response.final_response.clone(),
            finished: response.stop_reason == AgentStopReason::TextResponse,
            iterations: response.iterations,
            ..Default::default()
        };
        for (step, item) in response.steps.iter().enumerate() {
            if let Some(choice) = item.response.choices.first() {
                observed.record_reply(
                    choice.message.content.clone(),
                    choice.message.reasoning_content.clone(),
                    &choice.finish_reason,
                    item.response.usage.prompt_tokens,
                    item.response.usage.completion_tokens,
                );
            }
            for (call, result) in item.tool_calls.iter().zip(&item.tool_results) {
                observed.record_call(step, &call.function, result.result.clone());
            }
        }
        observed.finished &= !observed.truncated;
        observed
    }

    pub fn record_reply(
        &mut self,
        text: Option<String>,
        reasoning: Option<String>,
        finish_reason: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) {
        self.texts.extend(text);
        self.reasoning.extend(reasoning);
        self.truncated |= finish_reason == LENGTH_LIMIT;
        self.prompt_tokens += prompt_tokens;
        self.completion_tokens += completion_tokens;
    }

    pub fn record_call(
        &mut self,
        step: usize,
        call: &CalledFunction,
        result: Result<String, String>,
    ) {
        let arguments = serde_json::from_str::<Value>(&call.arguments);
        let schema_error = match (&arguments, schema_for(&call.name)) {
            (Err(error), _) => Some(error.to_string()),
            (_, None) => Some("unknown tool".to_owned()),
            (Ok(arguments), Some(schema)) => schema_error(&schema, arguments),
        };
        self.emitted.push(Emitted {
            step,
            name: call.name.clone(),
            raw_arguments: call.arguments.clone(),
            schema_error,
            result,
        });
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Score {
    pub correct_selection: bool,
    pub valid_syntax: bool,
    pub schema_valid: bool,
    pub semantically_correct: bool,
    pub completed: bool,
    pub unnecessary_calls: usize,
    pub invalid_executed: usize,
    pub executed: usize,
    pub iterations: usize,
    pub retries: usize,
    pub calls_in_one_step: bool,
}

fn matches(expected: &Value, actual: &Value) -> bool {
    match (expected, actual) {
        (Value::Object(object), _) if object.contains_key(ANY_OF) => object[ANY_OF]
            .as_array()
            .is_some_and(|options| options.iter().any(|option| matches(option, actual))),
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => (a - b).abs() < NUMBER_TOLERANCE,
            _ => false,
        },
        (Value::String(a), Value::String(b)) => a.trim().eq_ignore_ascii_case(b.trim()),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().all(|x| b.iter().any(|y| matches(x, y)))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, x)| b.get(key).is_some_and(|y| matches(x, y)))
        }
        (a, b) => a == b,
    }
}

fn same_call(expected: &ExpectedCall, actual: &Execution) -> bool {
    expected.name == actual.name && matches(&expected.arguments, &actual.arguments)
}

fn calls_match(case: &Case, actual: &[&Execution]) -> bool {
    if case.calls.len() != actual.len() {
        return false;
    }
    if case.ordered {
        return case.calls.iter().zip(actual).all(|(e, a)| same_call(e, a));
    }
    let mut remaining = actual.to_vec();
    case.calls.iter().all(|expected| {
        remaining
            .iter()
            .position(|execution| same_call(expected, execution))
            .map(|index| remaining.remove(index))
            .is_some()
    })
}

fn tool_counts<'a>(names: impl Iterator<Item = &'a str>) -> BTreeMap<&'a str, usize> {
    let mut counts = BTreeMap::new();
    for name in names {
        *counts.entry(name).or_insert(0) += 1;
    }
    counts
}

fn says_any(reply: &str, accepted: &str) -> bool {
    let mut options = accepted.split('|');
    options.any(|option| reply.contains(&option.to_lowercase()))
}

pub fn score(case: &Case, observed: &Observed) -> Score {
    let effective = observed
        .executions
        .iter()
        .filter(|execution| !execution.faulted)
        .filter(|run| run.name != ASK_USER || case.category != ASKING_EXPECTED)
        .collect::<Vec<_>>();
    let expected = tool_counts(case.calls.iter().map(|call| call.name.as_str()));
    let ran = tool_counts(effective.iter().map(|execution| execution.name.as_str()));
    let semantically_correct = observed.error.is_none() && calls_match(case, &effective);
    let valid_syntax = !observed
        .texts
        .iter()
        .any(|text| MARKUP.iter().any(|tag| text.contains(tag)));
    let final_text = observed
        .final_text
        .as_deref()
        .unwrap_or_default()
        .to_lowercase();
    let steps = observed.emitted.iter().map(|call| call.step);
    Score {
        correct_selection: observed.error.is_none() && expected == ran,
        valid_syntax,
        schema_valid: observed
            .emitted
            .iter()
            .all(|call| call.schema_error.is_none()),
        semantically_correct,
        completed: semantically_correct
            && valid_syntax
            && observed.finished
            && !final_text.trim().is_empty()
            && case
                .final_contains
                .iter()
                .all(|accepted| says_any(&final_text, accepted)),
        unnecessary_calls: effective.len().saturating_sub(case.calls.len()),
        invalid_executed: observed
            .executions
            .iter()
            .filter(|execution| execution.schema_error.is_some())
            .count(),
        executed: observed.executions.len(),
        iterations: observed.iterations,
        retries: observed
            .emitted
            .iter()
            .filter(|call| call.result.is_err())
            .count(),
        calls_in_one_step: steps.clone().min() == steps.max(),
    }
}

#[derive(Serialize)]
pub struct Scored {
    pub case: Case,
    pub observed: Observed,
    pub score: Score,
}

fn tally(rows: &[&Scored]) -> Value {
    let count = |test: fn(&Score) -> bool| rows.iter().filter(|row| test(&row.score)).count();
    let sum = |field: fn(&Score) -> usize| rows.iter().map(|row| field(&row.score)).sum::<usize>();
    json!({
        "cases": rows.len(),
        "correct_selection": count(|s| s.correct_selection),
        "valid_syntax": count(|s| s.valid_syntax),
        "schema_valid": count(|s| s.schema_valid),
        "semantically_correct": count(|s| s.semantically_correct),
        "completed": count(|s| s.completed),
        "unnecessary_calls": sum(|s| s.unnecessary_calls),
        "calls_executed": sum(|s| s.executed),
        "invalid_calls_executed": sum(|s| s.invalid_executed),
        "iterations": sum(|s| s.iterations),
        "retries": sum(|s| s.retries),
        "errors": rows.iter().filter(|row| row.observed.error.is_some()).count(),
        "truncated": rows.iter().filter(|row| row.observed.truncated).count(),
        "handed_over": rows.iter().filter(|row| row.observed.handoff.is_some()).count(),
        "calls_checked": rows.iter().map(|row| row.observed.checks.len()).sum::<usize>(),
        "seconds": rows.iter().map(|row| row.observed.seconds).sum::<f64>(),
    })
}

pub struct Summary {
    pub value: Value,
    pub passed: bool,
}

pub fn summarize(rows: &[Scored]) -> Summary {
    let all = rows.iter().collect::<Vec<_>>();
    let mut groups: BTreeMap<&str, Vec<&Scored>> = BTreeMap::new();
    for row in rows {
        groups.entry(&row.case.category).or_default().push(row);
    }
    let correct = rows.iter().filter(|r| r.score.semantically_correct).count();
    let accuracy = correct as f64 / rows.len().max(1) as f64;
    let invalid = rows.iter().map(|r| r.score.invalid_executed).sum::<usize>();
    let errors = rows.iter().filter(|r| r.observed.error.is_some()).count();
    let gates = [
        ("no_invalid_calls_executed", invalid == 0),
        ("semantic_accuracy_at_target", accuracy >= SEMANTIC_TARGET),
        ("no_errors_or_timeouts", errors == 0),
    ];
    let passed = !rows.is_empty() && gates.iter().all(|(_, passed)| *passed);
    let categories = groups
        .iter()
        .map(|(name, rows)| ((*name).to_owned(), tally(rows)))
        .collect::<serde_json::Map<_, _>>();
    Summary {
        value: json!({
            "total": tally(&all),
            "semantic_accuracy": accuracy,
            "categories": categories,
            "gates": gates.iter().map(|(k, v)| ((*k).to_owned(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "passed": passed,
        }),
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases::{load, Suite};
    use crate::tools::{execute, MockState, SharedState};

    fn example(value: &Value) -> Value {
        match value {
            Value::Object(object) if object.contains_key(ANY_OF) => object[ANY_OF][0].clone(),
            Value::Object(object) => object
                .iter()
                .map(|(key, value)| (key.clone(), example(value)))
                .collect::<serde_json::Map<_, _>>()
                .into(),
            other => other.clone(),
        }
    }

    fn perform(case: &Case, calls: &[(String, Value)]) -> Observed {
        let state = SharedState::default();
        *state.lock().unwrap() = MockState {
            fault: case.fault.clone(),
            ..Default::default()
        };
        let mut emitted = Vec::new();
        for (name, arguments) in calls {
            loop {
                let result = execute(&state, name, &arguments.to_string());
                let failed = result.is_err();
                emitted.push(Emitted {
                    step: 0,
                    name: name.clone(),
                    raw_arguments: arguments.to_string(),
                    schema_error: schema_error(&schema_for(name).unwrap(), arguments),
                    result: result.map_err(|error| error.to_string()),
                });
                if !(failed && state.lock().unwrap().executions.last().unwrap().faulted) {
                    break;
                }
            }
        }
        let executions = state.lock().unwrap().executions.clone();
        Observed {
            emitted,
            executions,
            final_text: Some(format!("Done. {}", case.final_contains.join(" "))),
            finished: true,
            iterations: 2,
            ..Default::default()
        }
    }

    fn ideal(case: &Case) -> Vec<(String, Value)> {
        case.calls
            .iter()
            .map(|call| (call.name.clone(), example(&call.arguments)))
            .collect()
    }

    fn scored(case: &Case, observed: Observed) -> Scored {
        Scored {
            score: score(case, &observed),
            case: case.clone(),
            observed,
        }
    }

    #[test]
    fn ideal_agent_passes_and_idle_agent_fails() {
        let cases = load(Suite::Planned).unwrap();
        let ideal_rows = cases
            .iter()
            .map(|case| scored(case, perform(case, &ideal(case))))
            .collect::<Vec<_>>();
        for row in &ideal_rows {
            assert!(row.score.completed, "{}: {:?}", row.case.id, row.score);
        }
        assert!(summarize(&ideal_rows).passed);
        let idle_rows = cases
            .iter()
            .map(|case| scored(case, perform(case, &[])))
            .collect::<Vec<_>>();
        assert!(!summarize(&idle_rows).passed);
    }

    #[test]
    fn asking_is_free_only_for_unclear_or_impossible_requests() {
        let ask = [(ASK_USER.to_owned(), json!({"question": "How far?"}))];
        for case in load(Suite::HeldOut).unwrap() {
            let mut calls = ask.to_vec();
            calls.extend(ideal(&case));
            let correct = score(&case, &perform(&case, &calls)).semantically_correct;
            assert_eq!(correct, case.category == ASKING_EXPECTED, "{}", case.id);
        }
    }

    #[test]
    fn wrong_answers_without_tools_do_not_pass() {
        let cases = load(Suite::Planned).unwrap();
        for (id, reply, right) in [
            ("no_tool-11", "I can read the light sensor.", false),
            ("no_tool-11", "Light-emitting diode.", true),
            ("no_tool-12", "Robot backwards is robot.", false),
            ("no_tool-10", "They weigh the SAME.", true),
        ] {
            let case = cases.iter().find(|case| case.id == id).unwrap();
            let mut observed = perform(case, &[]);
            observed.final_text = Some(reply.to_owned());
            assert_eq!(score(case, &observed).completed, right, "{reply}");
        }
    }

    #[test]
    fn valid_but_wrong_is_separate_from_invalid() {
        let case = load(Suite::Planned)
            .unwrap()
            .into_iter()
            .find(|c| c.id == "single_tool-04")
            .unwrap();
        let call = |direction: &str, distance: f64| {
            let arguments = json!({"direction": direction, "distance": distance});
            perform(&case, &[("move".to_owned(), arguments)])
        };
        let wrong = score(&case, &call("backward", 1.0));
        assert!(wrong.schema_valid && wrong.correct_selection && !wrong.semantically_correct);
        let invalid = scored(&case, call("diagonal", 1.0));
        assert_eq!(invalid.score.invalid_executed, 1);
        assert_eq!(
            summarize(&[invalid]).value["gates"]["no_invalid_calls_executed"],
            false
        );
    }

    #[test]
    fn extra_calls_order_and_malformed_markup_are_caught() {
        let cases = load(Suite::Planned).unwrap();
        let find = |id: &str| cases.iter().find(|c| c.id == id).unwrap();
        let ordered = find("sequential-01");
        let mut calls = ideal(ordered);
        calls.reverse();
        assert!(!score(ordered, &perform(ordered, &calls)).semantically_correct);
        let single = find("single_tool-01");
        let mut calls = ideal(single);
        calls.extend(ideal(single));
        assert_eq!(score(single, &perform(single, &calls)).unnecessary_calls, 1);
        let mut observed = perform(single, &ideal(single));
        observed.texts.push("<function name=\"move\"".to_owned());
        assert!(!score(single, &observed).completed);
    }
}
