//! Shared schema-to-value grammar adapter for native XML tool dialects.
//! Compose native llguidance JSON subgrammars for values with identical wire
//! syntax. XML strings deliberately use raw literals, not JSON quoted strings.
//! Unsupported constraints remain runtime validation responsibilities.
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use serde_json::{Map, Value};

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
        schema: &Value,
        strict: bool,
        fallback: &str,
    ) -> String {
        if !strict {
            return fallback.to_owned();
        }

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

/// Convert raw XML text for a strict tool. Never turn invalid booleans into
/// false, or the string "null" into null. Invalid lexical values are preserved
/// so the runtime JSON Schema validator can reject them.
pub(crate) fn coerce_strict_xml_value(raw: &str, schema: &Value) -> Value {
    match schema.get("type").and_then(Value::as_str) {
        Some("integer" | "number" | "boolean" | "null" | "array" | "object") => {
            serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.into()))
        }
        _ => Value::String(raw.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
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
        let mut values = XmlSchemaGrammars::default();
        let channel = values.value_rule(
            "xml_channel",
            &json!({"type":"integer","minimum":1,"maximum":8}),
            true,
            "raw",
        );
        let enabled = values.value_rule("xml_enabled", &json!({"type":"boolean"}), true, "raw");
        let mode = values.value_rule(
            "xml_mode",
            &json!({"type":"string","enum":["walk","stop"]}),
            true,
            "raw",
        );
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

    #[test]
    fn strict_coercion_preserves_invalid_inputs_for_the_validator() {
        assert_eq!(
            coerce_strict_xml_value("maybe", &json!({"type":"boolean"})),
            json!("maybe")
        );
        assert_eq!(
            coerce_strict_xml_value("false", &json!({"type":"boolean"})),
            json!(false)
        );
        assert_eq!(
            coerce_strict_xml_value("null", &json!({"type":"string"})),
            json!("null")
        );
        assert_eq!(
            coerce_strict_xml_value("[1,2]", &json!({"type":"array"})),
            json!([1, 2])
        );
        assert_eq!(
            coerce_strict_xml_value("7", &json!({"type":"integer"})),
            json!(7)
        );
    }
}
