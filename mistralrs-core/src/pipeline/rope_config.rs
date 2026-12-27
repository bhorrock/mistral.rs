use anyhow::Result;
use serde_json::{Map, Value};

const ROPE_PARAMETERS: &str = "rope_parameters";

/// Mirrors the `rope_parameters` that Transformers 5 saves into the older fields most model configs read.
pub(crate) fn mirror_rope_parameters(config: &str) -> Result<String> {
    if !config.contains(ROPE_PARAMETERS) {
        return Ok(config.to_string());
    }
    let mut value: Value = serde_json::from_str(config)?;
    mirror_in_value(&mut value);
    Ok(serde_json::to_string(&value)?)
}

fn mirror_in_value(value: &mut Value) {
    let Value::Object(config) = value else {
        return;
    };
    if let Some(Value::Object(rope)) = config.get(ROPE_PARAMETERS).cloned() {
        // Gemma 3 and similar models keep one set of parameters per attention type.
        if let Some(Value::Object(full)) = rope.get("full_attention") {
            mirror_fields(config, full);
            if let Some(theta) = rope
                .get("sliding_attention")
                .and_then(|sliding| sliding.get("rope_theta"))
            {
                config.insert("rope_local_base_freq".to_string(), theta.clone());
            }
        } else {
            mirror_fields(config, &rope);
        }
    }
    for (key, value) in config.iter_mut() {
        if key != ROPE_PARAMETERS {
            mirror_in_value(value);
        }
    }
}

// Same precedence as Transformers: nested theta and partial factor win, but a top-level `rope_scaling` stays.
fn mirror_fields(config: &mut Map<String, Value>, rope: &Map<String, Value>) {
    for key in ["rope_theta", "partial_rotary_factor"] {
        if let Some(value) = rope.get(key).filter(|value| !value.is_null()) {
            config.insert(key.to_string(), value.clone());
        }
    }
    let kind = rope.get("rope_type").or_else(|| rope.get("type"));
    let scaled = kind.is_some_and(|kind| kind != "default") || rope.contains_key("mrope_section");
    if !scaled || config.get("rope_scaling").is_some_and(|s| !s.is_null()) {
        return;
    }
    let mut scaling = rope.clone();
    // Model configs differ in which of the two names they read.
    if let Some(kind) = kind {
        scaling.insert("rope_type".to_string(), kind.clone());
        scaling.insert("type".to_string(), kind.clone());
    }
    config.insert("rope_scaling".to_string(), Value::Object(scaling));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_models::{gemma3::config::Gemma3TextConfig, qwen3_vl};
    use serde_json::json;

    // No model defaults to these, so a dropped value shows up.
    const THETA: f64 = 123456.0;
    const LOCAL_THETA: f64 = 777.0;

    #[test]
    fn type_is_available_under_both_names() {
        for key in ["type", "rope_type"] {
            let config = json!({"rope_parameters": {key: "dynamic", "alpha": 1000.0}}).to_string();
            let config: Value =
                serde_json::from_str(&mirror_rope_parameters(&config).unwrap()).unwrap();
            let scaling = &config["rope_scaling"];
            assert_eq!([&scaling["type"], &scaling["rope_type"]], ["dynamic"; 2]);
        }
    }

    #[test]
    fn mixed_layouts_resolve_like_transformers() {
        let config = json!({
            "rope_theta": 7.0,
            "rope_scaling": {"rope_type": "linear", "factor": 2.0},
            "rope_parameters": {"rope_theta": 9.0, "rope_type": "linear", "factor": 4.0}
        });
        let config: Value =
            serde_json::from_str(&mirror_rope_parameters(&config.to_string()).unwrap()).unwrap();
        assert_eq!(config["rope_theta"], 9.0);
        assert_eq!(config["rope_scaling"]["factor"], 2.0);
    }

    #[test]
    fn nested_text_configs_keep_layer_types_and_mrope() {
        let config = json!({"text_config": {
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "sliding_window": 32,
            "rope_parameters": {
                "full_attention": {"rope_theta": THETA, "rope_type": "linear", "factor": 8.0},
                "sliding_attention": {"rope_theta": LOCAL_THETA, "rope_type": "default"}
            }
        }});
        let config: Value =
            serde_json::from_str(&mirror_rope_parameters(&config.to_string()).unwrap()).unwrap();
        let gemma: Gemma3TextConfig =
            serde_json::from_value(config["text_config"].clone()).unwrap();
        assert_eq!(gemma.rope_theta, THETA);
        assert_eq!(gemma.rope_local_base_freq, LOCAL_THETA);
        assert!(gemma.rope_scaling.is_some());

        let config = json!({"text_config": {"rope_parameters": {
            "rope_theta": THETA, "rope_type": "default", "mrope_section": [2, 3, 3]
        }}});
        let config: Value =
            serde_json::from_str(&mirror_rope_parameters(&config.to_string()).unwrap()).unwrap();
        let config = &config["text_config"];
        assert_eq!(config["rope_theta"], THETA);
        let mrope: qwen3_vl::config::MRopeScaling =
            serde_json::from_value(config["rope_scaling"].clone()).unwrap();
        assert_eq!(mrope.mrope_section, [2, 3, 3]);
    }

    #[test]
    fn old_configs_are_untouched() {
        let config = r#"{ "rope_theta": 1e6, "rope_scaling": null }"#;
        assert_eq!(mirror_rope_parameters(config).unwrap(), config);
    }
}
