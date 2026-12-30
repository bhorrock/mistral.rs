mod prompt;
use std::collections::HashMap;

use anyhow::{ensure, Result};
use serde::Deserialize;

#[derive(Deserialize)]
pub(crate) struct Config {
    pub decision: DecisionConfig,
    pub decision_template: String,
    #[serde(flatten)]
    pub backbone: super::mistral::Config,
}

#[derive(Deserialize)]
pub(crate) struct DecisionConfig {
    labels: HashMap<String, Vec<String>>,
    temperature: HashMap<String, f64>,
    noul_options: [String; 2],
    max_questions: usize,
    max_candidates_per_read: usize,
    max_input_tokens: usize,
    readout_token_id: u32,
    state_end_token_id: u32,
}

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json)?;
        let d = &config.decision;
        for kind in ["choice", "score", "noul"] {
            ensure!(
                d.labels.get(kind).is_some_and(|v| v.len() >= 2)
                    && d.temperature
                        .get(kind)
                        .is_some_and(|v| v.is_finite() && *v > 0.),
                "Invalid decision settings for {kind}"
            );
        }
        ensure!(
            d.readout_token_id != d.state_end_token_id && d.noul_options == ["false", "true"],
            "Invalid Nemotron decision tokens or boolean options"
        );
        ensure!(
            config.backbone.sliding_window.is_none()
                && config.backbone.quantization_config.is_none(),
            "Expected a full-attention Nemotron Decision BF16 checkpoint"
        );
        Ok(config)
    }
}
mod packed;
mod scoring;
