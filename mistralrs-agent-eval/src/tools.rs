//! Deterministic mock robot tools with a shared execution log.
use anyhow::{bail, Result};
use mistralrs::{CalledFunction, Function, Tool, ToolCallbackType, ToolType};
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

use crate::cases::Fault;

#[derive(Clone, Debug, Serialize)]
pub struct Execution {
    pub name: String,
    pub arguments: Value,
    pub schema_error: Option<String>,
    pub faulted: bool,
}

#[derive(Default)]
pub struct MockState {
    pub executions: Vec<Execution>,
    pub fault: Option<Fault>,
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

pub fn schema_for(name: &str) -> Option<Value> {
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
    let fault = {
        let mut state = state.lock().unwrap();
        let fault = match state.fault.as_mut() {
            Some(fault) if fault.tool == name && fault.times > 0 => {
                fault.times -= 1;
                Some(fault.error.clone())
            }
            _ => None,
        };
        state.executions.push(Execution {
            name: name.to_owned(),
            arguments: arguments.clone(),
            schema_error,
            faulted: fault.is_some(),
        });
        fault
    };
    if let Some(error) = fault {
        bail!("{error}");
    }
    Ok(respond(name, &arguments)?.to_string())
}

pub fn register(state: &SharedState, strict: Option<bool>) -> Vec<(Tool, ToolCallbackType)> {
    schemas()
        .into_iter()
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
            let callback =
                move |call: &CalledFunction, _: &_| execute(&state, &call.name, &call.arguments);
            (tool, ToolCallbackType::Sync(Arc::new(callback)))
        })
        .collect()
}
