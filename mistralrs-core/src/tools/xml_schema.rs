//! Shared schema-to-value grammar adapter for native XML tool dialects.
//! Compose native llguidance JSON subgrammars for values with identical wire
//! syntax. XML strings deliberately use raw literals, not JSON quoted strings.
//! Unsupported constraints remain runtime validation responsibilities.
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use mistralrs_mcp::Function;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

const DEFINITION_KEYS: [&str; 2] = ["$defs", "definitions"];
// Keywords about which values are allowed, or whose meaning flips or shifts once those are gone.
const VALUE_KEYS: [&str; 20] = [
    "enum",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "contains",
    "not",
    "if",
    "then",
    "else",
];

#[derive(Default)]
pub(crate) struct XmlSchemaGrammars {
    subgrammars: Vec<GrammarWithLexer>,
}

impl XmlSchemaGrammars {
    /// Return a value production for a declared property. The fallback is a
    /// dialect-specific production (including its empty-value handling).
    pub(crate) fn value_rule(
        &mut self,
        name: &str,
        key: &str,
        function: &Function,
        fallback: &str,
    ) -> String {
        let parameters = function.parameters.as_ref();
        let schema = parameters
            .and_then(|parameters| parameters.get("properties"))
            .and_then(|properties| properties.get(key));
        let (Some(schema), Some(true)) = (schema, function.strict) else {
            return fallback.to_owned();
        };

        let ty = schema.get("type").and_then(Value::as_str);
        // String enums and constants are *raw XML text*. Restrict only when
        // every alternative can be represented safely in both dialects.
        let values = schema.get("const").map(|v| vec![v]).or_else(|| {
            schema
                .get("enum")
                .and_then(Value::as_array)
                .map(|v| v.iter().collect())
        });
        if let Some(values) = values.as_ref() {
            if (ty.is_none() || ty == Some("string"))
                && !values.is_empty()
                && values.iter().all(|v| {
                    v.as_str().is_some_and(|s| {
                        !s.is_empty() && !s.contains(['<', '&', '\r', '\n']) && !s.contains("]]>")
                    })
                })
            {
                let literals = values
                    .iter()
                    .map(|v| serde_json::to_string(v).expect("JSON string"))
                    .collect::<Vec<_>>();
                return format!("({})", literals.join(" | "));
            }
            // An unsupported enum should not accidentally become a different
            // lexical language; the full validator checks it at execution.
        }

        if matches!(ty, Some("array" | "object")) {
            let Some(container) = container_schema(schema, parameters) else {
                return fallback.to_owned();
            };
            self.subgrammars.push(GrammarWithLexer {
                name: Some(name.to_owned()),
                json_schema: Some(container),
                ..Default::default()
            });
            return format!("@{name}");
        }

        let Some(ty @ ("integer" | "number" | "boolean" | "null")) = ty else {
            return fallback.to_owned();
        };
        // Preserve the native lexical type and supported numeric bounds.
        // Do not copy refs/conditionals: they may depend on the root schema.
        let mut sub = Map::new();
        sub.insert("type".into(), Value::String(ty.into()));
        if matches!(ty, "integer" | "number") {
            for key in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
                if let Some(v) = schema.get(key).filter(|v| v.is_number()) {
                    sub.insert(key.into(), v.clone());
                }
            }
        }
        // Native scalar enums/const are handled by llguidance itself.
        for key in ["enum", "const"] {
            if let Some(v) = schema.get(key) {
                sub.insert(key.into(), v.clone());
            }
        }
        self.subgrammars.push(GrammarWithLexer {
            name: Some(name.to_owned()),
            json_schema: Some(Value::Object(sub)),
            ..Default::default()
        });
        format!("@{name}")
    }

    pub(crate) fn finish(self, lark: String) -> TopLevelGrammar {
        self.append_to(TopLevelGrammar {
            grammars: vec![GrammarWithLexer::from_lark(lark)],
            max_tokens: None,
        })
    }

    pub(crate) fn append_to(self, mut grammar: TopLevelGrammar) -> TopLevelGrammar {
        grammar.grammars.extend(self.subgrammars);
        grammar
    }
}

/// Keep argument types and structure but not value limits, so decoding never swaps a value for an allowed one.
pub(crate) fn without_value_limits(function: &Function) -> Function {
    let mut function = function.clone();
    for key in SHARED_SCHEMA_KEYS {
        let entry = function.parameters.as_mut().and_then(|p| p.get_mut(key));
        if let Some(Value::Object(schemas)) = entry {
            schemas.values_mut().for_each(remove_value_limits);
        }
    }
    function
}

fn remove_value_limits(schema: &mut Value) {
    let Value::Object(schema) = schema else {
        return;
    };
    if let (None, Some(Value::Array(values))) = (schema.get("type"), schema.get("enum")) {
        let types = values.iter().map(|v| json!(json_type(v))).collect();
        schema.insert("type".into(), Value::Array(types));
    }
    schema.retain(|key, _| !VALUE_KEYS.contains(&key.as_str()));
    for (key, value) in schema.iter_mut() {
        match (key.as_str(), value) {
            ("type", ty) => allow_fractions(ty),
            (
                "properties" | "patternProperties" | "$defs" | "definitions",
                Value::Object(schemas),
            ) => schemas.values_mut().for_each(remove_value_limits),
            ("anyOf" | "oneOf" | "allOf" | "prefixItems" | "items", Value::Array(schemas)) => {
                schemas.iter_mut().for_each(remove_value_limits);
            }
            ("items" | "additionalProperties", schema) => remove_value_limits(schema),
            _ => {}
        }
    }
}

// An integer rule would cut 2.5 down to 2, so let the validator see the fraction.
fn allow_fractions(ty: &mut Value) {
    match ty {
        Value::String(name) if name == "integer" => *ty = json!("number"),
        Value::Array(types) => {
            types.iter_mut().for_each(allow_fractions);
            let mut seen = Vec::new();
            types.retain(|ty| {
                let new = !seen.contains(ty);
                seen.push(ty.clone());
                new
            });
        }
        _ => {}
    }
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// A self-contained copy of a list or object schema, or `None` if a reference would dangle.
fn container_schema(schema: &Value, root: Option<&HashMap<String, Value>>) -> Option<Value> {
    let mut container = schema.as_object()?.clone();
    for key in DEFINITION_KEYS {
        if let Some(definitions) = root.and_then(|root| root.get(key)) {
            container.entry(key).or_insert_with(|| definitions.clone());
        }
    }
    // Leave keywords llguidance cannot express to the runtime validator.
    container.insert("x-guidance".into(), json!({"lenient": true}));
    let container = Value::Object(container);
    references_resolve(&container, &container).then_some(container)
}

fn references_resolve(value: &Value, root: &Value) -> bool {
    match value {
        Value::Object(object) => object.iter().all(|(key, value)| match value.as_str() {
            Some(reference) if key == "$ref" => reference
                .strip_prefix('#')
                .is_some_and(|pointer| root.pointer(pointer).is_some()),
            _ => references_resolve(value, root),
        }),
        Value::Array(items) => items.iter().all(|item| references_resolve(item, root)),
        _ => true,
    }
}

// Only these root keys are kept, so sibling requirements cannot reject a lone argument.
const SHARED_SCHEMA_KEYS: [&str; 4] = ["$schema", "$defs", "definitions", "properties"];

/// Convert raw XML text for a strict tool. Never turn invalid booleans into
/// false, or the string "null" into null. Invalid lexical values are preserved
/// so the runtime JSON Schema validator can reject them.
pub(crate) fn coerce_strict_xml_value(raw: &str, key: &str, function: &Function) -> Value {
    let text = Value::String(raw.into());
    let schema = function
        .parameters
        .as_ref()
        .and_then(|parameters| parameters.get("properties"))
        .and_then(|properties| properties.get(key));
    let Some(schema) = schema else {
        return text;
    };
    match schema.get("type").and_then(Value::as_str) {
        Some("integer" | "number" | "boolean" | "null" | "array" | "object") => {}
        Some(_) => return text,
        // Unions, references and untyped enums: text wins whenever the schema allows it.
        None if argument_is_valid(&text, key, function) => return text,
        None => {}
    }
    serde_json::from_str(raw.trim()).unwrap_or(text)
}

fn argument_is_valid(value: &Value, key: &str, function: &Function) -> bool {
    let mut function = function.clone();
    if let Some(parameters) = function.parameters.as_mut() {
        parameters.retain(|name, _| SHARED_SCHEMA_KEYS.contains(&name.as_str()));
    }
    function
        .validate_strict_arguments(&json!({ key: value }).to_string())
        .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    struct GreedyEnv(toktrie::TokTrie);
    impl toktrie::TokenizerEnv for GreedyEnv {
        fn tok_trie(&self) -> &toktrie::TokTrie {
            &self.0
        }
        fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<toktrie::TokenId> {
            self.0.greedy_tokenize(bytes)
        }
        fn tokenize_is_canonical(&self) -> bool {
            false
        }
    }

    #[test]
    fn native_subgrammars_constrain_xml_values() {
        let function = strict_function(json!({
            "channel": {"type":"integer","minimum":1,"maximum":8},
            "enabled": {"type":"boolean"},
            "mode": {"type":"string","enum":["walk","stop"]}
        }));
        let mut values = XmlSchemaGrammars::default();
        let channel = values.value_rule("xml_channel", "channel", &function, "raw");
        let enabled = values.value_rule("xml_enabled", "enabled", &function, "raw");
        let mode = values.value_rule("xml_mode", "mode", &function, "raw");
        let grammar = values.finish(format!(r#"start: "<channel>" {channel} "</channel>" "<enabled>" {enabled} "</enabled>" "<mode>" {mode} "</mode>""#));
        let mut bytes = (0u8..=127).map(|b| vec![b]).collect::<Vec<_>>();
        let eos = bytes.len() as u32;
        bytes.push(Vec::new());
        let trie =
            toktrie::TokTrie::from(&toktrie::TokRxInfo::new(bytes.len() as u32, eos), &bytes);
        let env: toktrie::TokEnv = Arc::new(GreedyEnv(trie.clone()));
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let accepts = |s: &str| {
            let mut matcher = llguidance::Matcher::new(factory.create_parser(grammar.clone()));
            for token in trie.greedy_tokenize(s.as_bytes()) {
                if !matcher.compute_mask().unwrap().is_allowed(token) {
                    return false;
                }
                matcher.consume_token(token).unwrap();
            }
            matcher.is_accepting().unwrap()
        };
        let call = |channel: &str, enabled: &str, mode: &str| {
            format!("<channel>{channel}</channel><enabled>{enabled}</enabled><mode>{mode}</mode>")
        };
        assert!(accepts(&call("7", "true", "walk")));
        assert!(accepts(&call("1", "false", "stop")));
        for (channel, enabled, mode) in [
            ("9", "true", "walk"),
            ("x", "true", "walk"),
            ("7", "maybe", "walk"),
            ("7", "true", "fly"),
            ("7", "true", "\"walk\""),
        ] {
            assert!(
                !accepts(&call(channel, enabled, mode)),
                "{channel} {enabled} {mode}"
            );
        }
    }

    fn strict_function(properties: Value) -> Function {
        let required = properties.as_object().unwrap().keys().collect::<Vec<_>>();
        Function {
            name: "invoke".into(),
            description: None,
            strict: Some(true),
            parameters: serde_json::from_value(json!({
                "type": "object",
                "required": required,
                "properties": properties,
                "$defs": {"count": {"type": "integer"}, "label": {"type": "string"}}
            }))
            .unwrap(),
        }
    }

    #[test]
    fn unresolvable_container_references_fall_back() {
        let function = strict_function(json!({
            "good": {"type":"array","items":{"$ref":"#/$defs/count"}},
            "bad": {"type":"array","items":{"$ref":"#/$defs/missing"}},
            "external": {"type":"array","items":{"$ref":"https://example.invalid/x"}}
        }));
        let mut values = XmlSchemaGrammars::default();
        assert_eq!(values.value_rule("v", "good", &function, "raw"), "@v");
        assert_eq!(values.value_rule("v", "bad", &function, "raw"), "raw");
        assert_eq!(values.value_rule("v", "external", &function, "raw"), "raw");
    }

    #[test]
    fn value_limits_are_removed_but_structure_is_kept() {
        let function = strict_function(json!({
            "level": {"type":"integer","minimum":1,"maximum":5},
            "mode": {"enum":["on","off",null]},
            "kind": {"const":"lamp"},
            "steps": {"type":"array","minItems":1,"items":{"anyOf":[
                {"type":"object","required":["enum"],"additionalProperties":false,
                    "properties":{"enum":{"type":["integer","number"],"maximum":3}}},
                {"type":"string","pattern":"^a"}
            ]}}
        }));
        let relaxed = without_value_limits(&function);
        let parameters = relaxed.parameters.unwrap();
        assert_eq!(
            parameters["properties"],
            json!({
                "level": {"type":"number"},
                "mode": {"type":["string","null"]},
                "kind": {"const":"lamp"},
                "steps": {"type":"array","items":{"anyOf":[
                    {"type":"object","required":["enum"],"additionalProperties":false,
                        "properties":{"enum":{"type":["number"]}}},
                    {"type":"string"}
                ]}}
            })
        );
        assert_eq!(
            parameters["required"],
            function.parameters.unwrap()["required"]
        );
    }

    fn coerce(raw: &str, schema: Value) -> Value {
        let function = strict_function(json!({"value": schema, "other": {"type": "string"}}));
        coerce_strict_xml_value(raw, "value", &function)
    }

    #[test]
    fn strict_coercion_preserves_invalid_inputs_for_the_validator() {
        for (raw, schema, expected) in [
            ("maybe", json!({"type":"boolean"}), json!("maybe")),
            ("false", json!({"type":"boolean"}), json!(false)),
            ("null", json!({"type":"string"}), json!("null")),
            ("[1,2]", json!({"type":"array"}), json!([1, 2])),
            ("7", json!({"type":"integer"}), json!(7)),
        ] {
            assert_eq!(coerce(raw, schema.clone()), expected, "{raw} {schema}");
        }
    }

    #[test]
    fn strict_coercion_types_unions_references_and_untyped_enums() {
        let nullable = json!({"type":["integer","null"]});
        let any_of = json!({"anyOf":[{"type":"integer"},{"type":"null"}]});
        for (raw, schema, expected) in [
            ("7", nullable.clone(), json!(7)),
            ("null", nullable.clone(), json!(null)),
            ("seven", nullable, json!("seven")),
            ("7", any_of.clone(), json!(7)),
            ("null", any_of, json!(null)),
            ("1", json!({"enum":[1,2]}), json!(1)),
            ("1", json!({"enum":["1",1]}), json!("1")),
            ("true", json!({"const":true}), json!(true)),
            ("7", json!({"$ref":"#/$defs/count"}), json!(7)),
            ("7", json!({"$ref":"#/$defs/label"}), json!("7")),
            ("7", json!({"type":["string","integer"]}), json!("7")),
            ("null", json!({"type":["string","null"]}), json!("null")),
            ("7", json!({}), json!("7")),
        ] {
            assert_eq!(coerce(raw, schema.clone()), expected, "{raw} {schema}");
        }
    }
}
