use super::{config::DecisionConfig, prompt::DecisionPrompt};
use crate::{
    decision::{DecisionAnswer, DecisionRequest},
    external_conformance::decision::{Case, Confidence, CASES, TEMPERATURE},
};
use anyhow::Result;
use candle_core::{Device, Tensor};
use tokenizers::{
    models::wordlevel::WordLevel, pre_tokenizers::whitespace::WhitespaceSplit, Tokenizer,
};

const VOCAB: &[&str] = &[
    "[UNK]",
    "<|startoftext|>",
    "no",
    "yes",
    "Yes",
    "A",
    "B",
    "0",
    "1",
    "2",
];
const UNUSED_LOGIT: f32 = -100.;

fn decode(cases: &[Case], device: &Device) -> Result<Vec<DecisionAnswer>> {
    let vocab = VOCAB
        .iter()
        .enumerate()
        .map(|(i, s)| (s.to_string(), u32::try_from(i).unwrap()))
        .collect();
    let mut tokenizer = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    let cfg: DecisionConfig = serde_json::from_value(serde_json::json!({
        "d1_attention":"set","d1_codes":2,"d1_numbers":false,"d1_set_size":cases.len(),
        "d1_calibration":{"default":1.,"temperatures":{"noul":TEMPERATURE,"choice:small":TEMPERATURE,"score:3":TEMPERATURE}}
    }))?;
    let mut req = DecisionRequest::new("Please refund this charge.");
    for (i, case) in cases.iter().enumerate() {
        req = req.with_question(i.to_string(), case.question());
    }
    let prompt = DecisionPrompt::prepare(&req, &tokenizer, &cfg)?
        .next()
        .unwrap()?;
    let (plan, _) = prompt.plan(&tokenizer, &prompt.text)?;
    let readout = plan.code_readout();
    assert_eq!(readout.positions.len(), cases.len());
    let mut rows = Vec::new();
    for case in cases {
        let labels: &[&str] = match case {
            Case::Predicate => &["no", "Yes"],
            Case::Choice => &["A", "B"],
            Case::Score => &["0", "1", "2"],
        };
        let mut row = vec![UNUSED_LOGIT; readout.token_ids.len()];
        for (label, value) in labels.iter().zip(case.logits()) {
            let token = tokenizer.token_to_id(label).unwrap();
            row[readout.token_ids.binary_search(&token).unwrap()] = value;
        }
        rows.push(row);
    }
    let logits = Tensor::new(rows, device)?;
    let answers = plan.decode(&logits, &logits, &cfg.d1_calibration)?;
    Ok((0..cases.len())
        .map(|i| answers[&i.to_string()].clone())
        .collect())
}

fn check(device: &Device) -> Result<()> {
    for (case, answer) in CASES.into_iter().zip(decode(&CASES, device)?) {
        case.check(&answer, Confidence::Peak);
    }
    Ok(())
}
#[test]
fn calibrated_answers() -> Result<()> {
    check(&Device::Cpu)
}
#[cfg(feature = "metal")]
#[test]
fn metal_calibrated_answers() -> Result<()> {
    check(&Device::new_metal(0)?)
}
