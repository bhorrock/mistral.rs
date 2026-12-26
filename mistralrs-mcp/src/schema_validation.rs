//! Runtime validation of strict tool arguments, independent of wire format.
use serde_json::Value;

struct DenyExternal;
impl jsonschema::Retrieve for DenyExternal {
    fn retrieve(
        &self,
        _: &jsonschema::Uri<String>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err("external JSON Schema references are disabled".into())
    }
}

pub(crate) fn validate(schema: &Value, arguments: &str) -> anyhow::Result<()> {
    let instance: Value = serde_json::from_str(arguments)
        .map_err(|e| anyhow::anyhow!("invalid tool arguments JSON: {e}"))?;
    anyhow::ensure!(instance.is_object(), "tool arguments must be an object");
    let validator = jsonschema::options()
        .with_retriever(DenyExternal)
        .build(schema)
        .map_err(|e| anyhow::anyhow!("invalid tool schema: {e}"))?;
    validator
        .validate(&instance)
        .map_err(|e| anyhow::anyhow!("invalid tool arguments at {}: {e}", e.instance_path))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_nested_constraints_and_references() {
        let schema = json!({
            "type":"object", "additionalProperties":false,
            "required":["channel","options","label"],
            "properties":{
                "channel":{"type":"integer","minimum":1,"maximum":8},
                "options":{"$ref":"#/$defs/options"},
                "label":{"type":"string","const":"null"}
            },
            "$defs":{"options":{"type":"array","items":{"type":"boolean"},"minItems":1}}
        });
        assert!(validate(&schema, r#"{"channel":7,"options":[true],"label":"null"}"#).is_ok());
        for bad in [
            r#"{"channel":9,"options":[true],"label":"null"}"#,
            r#"{"channel":"7","options":[true],"label":"null"}"#,
            r#"{"channel":7,"options":["false"],"label":"null"}"#,
            r#"{"channel":7,"options":[true],"label":null}"#,
            r#"{"channel":7,"options":[true]}"#,
            r#"{"channel":7,"options":[true],"label":"null","extra":1}"#,
            "[]",
            "{",
        ] {
            assert!(validate(&schema, bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_invalid_and_external_schemas() {
        assert!(validate(&json!({"type":"imaginary"}), "{}").is_err());
        assert!(validate(&json!({"$ref":"https://example.invalid/schema"}), "{}").is_err());
    }
}
