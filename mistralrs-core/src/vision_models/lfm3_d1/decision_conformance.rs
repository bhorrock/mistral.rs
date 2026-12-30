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

#[cfg(feature = "cuda")]
#[test]
fn cuda_calibrated_answers() -> Result<()> {
    check(&Device::new_cuda(0)?)
}

mod backend_equivalence {
    use super::super::{attention_mask, prompt::DecisionPlan};
    use crate::attention::{
        backend_equivalence::packed::{check, Layout, BLOCKS, STATE},
        AttentionMask, Sdpa,
    };
    use candle_core::{DType, Device, Result, Tensor};
    const CHUNK: usize = 16;

    fn set_attention(device: &Device, dtype: DType) -> Result<()> {
        let mut question_ids = vec![-1; STATE];
        for (index, length) in BLOCKS.into_iter().enumerate() {
            question_ids.extend(std::iter::repeat_n(
                i32::try_from(index + 1).unwrap(),
                length,
            ));
        }
        let n = question_ids.len();
        let plan = DecisionPlan {
            ids: vec![0; n],
            state_len: STATE,
            question_ids,
            slot_positions: vec![],
            questions: vec![],
            state_text: String::new(),
            state_json: None,
            state_offsets: vec![],
            box_edges: String::new(),
        };
        check(
            device,
            dtype,
            Layout::StateReadsQuestions,
            |q, k, v, params| {
                let mut chunks = Vec::new();
                for start in (0..n).step_by(CHUNK) {
                    let width = CHUNK.min(n - start);
                    let mask = attention_mask(&plan, start, width, dtype, device)?;
                    chunks.push(Sdpa.run_attention(
                        &q.narrow(2, start, width)?,
                        k,
                        v,
                        &AttentionMask::Custom(mask),
                        None,
                        params,
                    )?);
                }
                Tensor::cat(&chunks, 2)
            },
        )
    }
    #[test]
    fn chunked_set_mask() -> Result<()> {
        set_attention(&Device::Cpu, DType::F32)
    }
    #[cfg(feature = "metal")]
    #[test]
    fn metal_chunked_set_mask() -> Result<()> {
        set_attention(&Device::new_metal(0)?, DType::F16)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_chunked_set_mask() -> Result<()> {
        set_attention(&Device::new_cuda(0)?, DType::F16)
    }
}

// d1 state tokens attend to questions, so only the mapping from fixed slot logits is invariant.
fn check_mapping(device: &Device) -> Result<()> {
    crate::models::batch_invariance::check_decisions(
        |cases| decode(cases, device),
        |a, b| serde_json::to_value(a).unwrap() == serde_json::to_value(b).unwrap(),
    )
}

#[test]
fn slot_batch_invariance() -> Result<()> {
    check_mapping(&Device::Cpu)
}
#[cfg(feature = "metal")]
#[test]
fn metal_slot_batch_invariance() -> Result<()> {
    check_mapping(&Device::new_metal(0)?)
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_slot_batch_invariance() -> Result<()> {
    check_mapping(&Device::new_cuda(0)?)
}
