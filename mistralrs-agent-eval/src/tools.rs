//! Deterministic mock robot tools with a shared execution log.
use anyhow::{bail, Result};
use mistralrs::{CalledFunction, Function, Tool, ToolCallbackType, ToolType};
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

use crate::cases::Fault;

pub const DELEGATE: &str = "delegate";
pub const ASK_USER: &str = "ask_user";
const ASK_USER_DESCRIPTION: &str = "Ask the user one question. Use this when a request leaves out \
a value a tool needs, or asks for something no tool allows.";
const ASK_USER_RESULT: &str = "The question was sent. Do not call another tool. End your turn now \
by repeating the question to the user.";
// Reads, and writes that leave the same state when repeated. Movement is never retried here.
const REPEATABLE: [&str; 4] = [
    "get_battery_level",
    "get_sensor_readings",
    "set_led",
    "remember",
];
const MAX_AUTO_RETRIES: usize = 2;
const MOVE: &str = "move";
const NO_DISTANCE: &str =
    "refused: the user did not say how far to move. Do not choose a distance. \
Ask the user how far to move.";
const LENGTH_UNITS: [&str; 11] = [
    "m",
    "metre",
    "metres",
    "meter",
    "meters",
    "cm",
    "centimetre",
    "centimetres",
    "centimeter",
    "centimeters",
    "mm",
];
const AMOUNTS: [&str; 14] = [
    "a", "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "half", "quarter",
];

/// Agent-side help offered on top of the robot tools.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Aids {
    pub ask_user: bool,
    pub auto_retry: bool,
    /// Refuse movement unless the user's own words give a distance.
    pub distance_check: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Execution {
    pub name: String,
    pub arguments: Value,
    pub schema_error: Option<String>,
    pub faulted: bool,
    pub result: Option<String>,
    pub error: Option<String>,
    /// Run by the stronger model after a handover.
    pub by_expert: bool,
}

#[derive(Default)]
pub struct MockState {
    pub executions: Vec<Execution>,
    pub request: String,
    pub fault: Option<Fault>,
    pub expert_active: bool,
}

pub type SharedState = Arc<Mutex<MockState>>;

pub fn schemas() -> Vec<(&'static str, &'static str, Value)> {
    let object = |properties: Value, required: Value| {
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false
        })
    };
    let coordinate = json!({"type": "number", "minimum": -1, "maximum": 1});
    vec![
        (
            "get_battery_level",
            "Return the battery charge as a percentage.",
            object(json!({}), json!([])),
        ),
        (
            "move",
            "Drive the robot in one direction. Distance is in metres, from 0.1 to 5.",
            object(
                json!({
                    "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
                    "distance": {"type": "number", "minimum": 0.1, "maximum": 5}
                }),
                json!(["direction", "distance"]),
            ),
        ),
        (
            "set_led",
            "Turn the status LED on (true) or off (false). It has no colour or brightness control.",
            object(json!({"enabled": {"type": "boolean"}}), json!(["enabled"])),
        ),
        (
            "remember",
            "Store a text value under a key for later.",
            object(
                json!({"key": {"type": "string"}, "value": {"type": "string"}}),
                json!(["key", "value"]),
            ),
        ),
        (
            "get_sensor_readings",
            "Read one or more sensors.",
            object(
                json!({"sensors": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["temperature", "humidity", "light", "proximity"]},
                    "minItems": 1
                }}),
                json!(["sensors"]),
            ),
        ),
        (
            "set_pose",
            "Move the head to a position. Each coordinate is from -1 to 1.",
            object(
                json!({"position": object(
                    json!({"x": coordinate, "y": coordinate, "z": coordinate}),
                    json!(["x", "y", "z"]),
                )}),
                json!(["position"]),
            ),
        ),
    ]
}

/// Checked independently of the library so a missing library check is visible.
pub fn schema_error(schema: &Value, arguments: &Value) -> Option<String> {
    let validator = match jsonschema::options().build(schema) {
        Ok(validator) => validator,
        Err(error) => return Some(format!("bad schema: {error}")),
    };
    validator
        .validate(arguments)
        .err()
        .map(|error| format!("{} at {}", error, error.instance_path))
}

pub fn delegate_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "required": ["task"],
        "additionalProperties": false
    })
}

fn ask_user_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"],
        "additionalProperties": false
    })
}

pub fn schema_for(name: &str) -> Option<Value> {
    if name == ASK_USER {
        return Some(ask_user_schema());
    }
    if name == DELEGATE {
        return Some(delegate_schema());
    }
    schemas()
        .into_iter()
        .find(|(tool, _, _)| *tool == name)
        .map(|(_, _, schema)| schema)
}

fn respond(name: &str, arguments: &Value) -> Result<Value> {
    Ok(match name {
        "get_battery_level" => json!({"battery_percent": 73}),
        "move" => {
            json!({"status": "done", "direction": arguments["direction"], "distance": arguments["distance"]})
        }
        "set_led" => json!({"status": "done", "enabled": arguments["enabled"]}),
        "remember" => json!({"status": "stored", "key": arguments["key"]}),
        "get_sensor_readings" => {
            let Some(sensors) = arguments["sensors"].as_array() else {
                bail!("sensors must be an array");
            };
            let mut readings = serde_json::Map::new();
            for sensor in sensors.iter().filter_map(Value::as_str) {
                let value = match sensor {
                    "temperature" => json!(21.5),
                    "humidity" => json!(46),
                    "light" => json!(318),
                    "proximity" => json!(0.82),
                    other => bail!("unknown sensor {other}"),
                };
                readings.insert(sensor.to_owned(), value);
            }
            Value::Object(readings)
        }
        ASK_USER => json!(ASK_USER_RESULT),
        "set_pose" => json!({"status": "done", "position": arguments["position"]}),
        other => bail!("unknown tool {other}"),
    })
}

pub fn execute(state: &SharedState, name: &str, raw_arguments: &str) -> Result<String> {
    let arguments: Value = serde_json::from_str(raw_arguments)
        .unwrap_or_else(|_| Value::String(raw_arguments.to_owned()));
    let schema_error = match schema_for(name) {
        Some(schema) => schema_error(&schema, &arguments),
        None => Some(format!("unknown tool {name}")),
    };
    let mut state = state.lock().unwrap();
    let fault = match state.fault.as_mut() {
        Some(fault) if fault.tool == name && fault.times > 0 => {
            fault.times -= 1;
            Some(fault.error.clone())
        }
        _ => None,
    };
    let faulted = fault.is_some();
    let response = match fault {
        Some(error) => Err(anyhow::anyhow!(error)),
        None => respond(name, &arguments).map(|value| value.to_string()),
    };
    let by_expert = state.expert_active;
    state.executions.push(Execution {
        name: name.to_owned(),
        arguments: arguments.clone(),
        schema_error,
        faulted,
        result: response.as_ref().ok().cloned(),
        error: response.as_ref().err().map(ToString::to_string),
        by_expert,
    });
    response
}

/// Looks for an amount directly before a length unit, as in "75 cm", "2m" or "two and a half metres".
fn states_distance(request: &str) -> bool {
    let request = request.to_lowercase();
    let words = request
        .split(|c: char| !c.is_alphanumeric() && c != '.')
        .map(|word| word.trim_matches('.'))
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>();
    let is_amount = |word: &str| word.parse::<f64>().is_ok() || AMOUNTS.contains(&word);
    words.iter().enumerate().any(|(index, word)| {
        let unit = word.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        LENGTH_UNITS.contains(&unit)
            && (unit.len() < word.len() || index > 0 && is_amount(words[index - 1]))
    })
}

fn execute_with_retries(state: &SharedState, name: &str, raw_arguments: &str) -> Result<String> {
    let mut result = execute(state, name, raw_arguments);
    for _ in 0..MAX_AUTO_RETRIES {
        if result.is_ok() || !REPEATABLE.contains(&name) {
            break;
        }
        result = execute(state, name, raw_arguments);
    }
    result
}

pub fn register(
    state: &SharedState,
    strict: Option<bool>,
    aids: Aids,
) -> Vec<(Tool, ToolCallbackType)> {
    let ask_user = aids
        .ask_user
        .then(|| (ASK_USER, ASK_USER_DESCRIPTION, ask_user_schema()));
    schemas()
        .into_iter()
        .chain(ask_user)
        .map(|(name, description, schema)| {
            let tool = Tool {
                tp: ToolType::Function,
                function: Function {
                    name: name.to_owned(),
                    description: Some(description.to_owned()),
                    parameters: serde_json::from_value(schema).expect("object schema"),
                    strict,
                },
            };
            let state = Arc::clone(state);
            let run = if aids.auto_retry {
                execute_with_retries
            } else {
                execute
            };
            let callback =
                move |call: &CalledFunction, _: &_| run(&state, &call.name, &call.arguments);
            (tool, ToolCallbackType::Sync(Arc::new(callback)))
        })
        .collect()
}

/// Apply this last, so a move without a distance is refused before anything else sees the call.
pub fn require_distance(
    tools: Vec<(Tool, ToolCallbackType)>,
    state: &SharedState,
) -> Vec<(Tool, ToolCallbackType)> {
    tools
        .into_iter()
        .map(|(tool, callback)| {
            if tool.function.name != MOVE {
                return (tool, callback);
            }
            let state = Arc::clone(state);
            let check = move || {
                anyhow::ensure!(
                    states_distance(&state.lock().unwrap().request),
                    "{NO_DISTANCE}"
                );
                Ok(())
            };
            let callback = match callback {
                ToolCallbackType::Sync(run) => {
                    ToolCallbackType::Sync(Arc::new(move |call: &CalledFunction, context: &_| {
                        check()?;
                        run(call, context)
                    }))
                }
                ToolCallbackType::Async(run) => {
                    ToolCallbackType::Async(Arc::new(move |call| match check() {
                        Ok(()) => run(call),
                        Err(error) => Box::pin(std::future::ready(Err(error))),
                    }))
                }
            };
            (tool, callback)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movement_needs_a_distance_from_the_user() {
        for (request, allowed) in [
            ("Move forward.", false),
            ("Move somewhere nice.", false),
            ("If the reading is under 1, move backward.", false),
            ("Move forward 0.5 metres.", true),
            ("Go two and a half metres to the right.", true),
            ("Drive ahead 150cm.", true),
        ] {
            let state = SharedState::default();
            state.lock().unwrap().request = request.to_owned();
            let tools = register(&state, Some(true), Aids::default());
            let tools = require_distance(tools, &state);
            let (_, callback) = tools.iter().find(|(t, _)| t.function.name == MOVE).unwrap();
            let ToolCallbackType::Sync(callback) = callback else {
                panic!("expected a sync callback");
            };
            let call = CalledFunction {
                name: MOVE.to_owned(),
                arguments: r#"{"direction":"forward","distance":1}"#.to_owned(),
            };
            let result = callback(&call, &Default::default());
            assert_eq!(result.is_ok(), allowed, "{request}");
            let runs = state.lock().unwrap().executions.len();
            assert_eq!(runs, usize::from(allowed), "{request}");
        }
    }

    #[test]
    fn stated_distances_in_the_planned_cases_are_recognised() {
        for case in crate::cases::load(crate::cases::Suite::Planned).unwrap() {
            if case.calls.iter().any(|call| call.name == MOVE) {
                assert!(states_distance(&case.prompt), "{}", case.id);
            }
        }
    }

    #[test]
    fn auto_retry_repeats_safe_calls_but_never_movement() {
        for (name, arguments, runs, succeeds) in [
            ("get_battery_level", "{}", 2, true),
            ("move", r#"{"direction":"left","distance":1}"#, 1, false),
        ] {
            let state = SharedState::default();
            state.lock().unwrap().fault = Some(Fault {
                tool: name.to_owned(),
                error: "busy".to_owned(),
                times: 1,
            });
            let result = execute_with_retries(&state, name, arguments);
            assert_eq!(result.is_ok(), succeeds, "{name}");
            assert_eq!(state.lock().unwrap().executions.len(), runs, "{name}");
        }
    }
}
