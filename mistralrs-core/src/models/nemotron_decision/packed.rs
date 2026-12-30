use super::prompt::Question;
use crate::attention::{Sdpa, SdpaParams};
use candle_core::{Result, Tensor};

pub(super) struct Read {
    pub ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub marks: Vec<u32>,
    state: usize,
    packed: bool,
}

impl Read {
    pub fn new(state: &[u32], questions: &[Question<'_>], packed: bool) -> anyhow::Result<Self> {
        let mut ids = state.to_vec();
        let prefix = u32::try_from(state.len())?;
        let mut positions = (0..prefix).collect::<Vec<_>>();
        let mut marks = Vec::new();
        for question in questions {
            ids.extend_from_slice(&question.ids);
            positions.extend(prefix..u32::try_from(state.len() + question.ids.len())?);
            marks.push(u32::try_from(ids.len())? - 1);
        }
        Ok(Self {
            ids,
            positions,
            marks,
            state: state.len(),
            packed,
        })
    }

    pub fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        params: &SdpaParams,
    ) -> Result<Tensor> {
        let attend = |q: &Tensor, k: &Tensor, v: &Tensor| {
            Sdpa.run_attention_noflash(q, k, v, None, params, false)
        };
        if !self.packed {
            return attend(q, k, v);
        }
        // Separate rectangles keep the shared state blind to questions without a quadratic mask.
        let prefix = |t: &Tensor| t.narrow(2, 0, self.state);
        let mut parts = vec![attend(&prefix(q)?, &prefix(k)?, &prefix(v)?)?];
        let mut start = self.state;
        for &mark in &self.marks {
            let end = mark as usize + 1;
            let block = |t: &Tensor| t.narrow(2, start, end - start);
            let visible = |t: &Tensor| Tensor::cat(&[prefix(t)?, block(t)?], 2);
            parts.push(attend(&block(q)?, &visible(k)?, &visible(v)?)?);
            start = end;
        }
        Tensor::cat(&parts, 2)
    }
}

#[cfg(test)]
mod backend_equivalence {
    use super::*;
    use crate::{
        attention::backend_equivalence::packed::{check, Layout, BLOCKS, STATE},
        decision::DecisionQuestion,
    };
    use candle_core::{DType, Device};

    fn check_layout(device: &Device, dtype: DType) -> Result<()> {
        let source = DecisionQuestion::Noul {
            instructions: "test".into(),
            criteria: None,
        };
        let question = |len| Question {
            name: "q",
            source: &source,
            ids: vec![0; len],
            candidates: vec![1, 2],
            temperature: 1.,
        };
        let mut read = Read::new(&[0; STATE], &BLOCKS.map(question), true).unwrap();
        let mut start = STATE;
        for (mark, length) in read.marks.iter().zip(BLOCKS) {
            let end = start + length;
            assert_eq!(*mark as usize, end - 1);
            assert_eq!(
                &read.positions[start..end],
                &(u32::try_from(STATE).unwrap()..u32::try_from(STATE + length).unwrap())
                    .collect::<Vec<_>>()
            );
            start = end;
        }
        for (packed, layout) in [(true, Layout::StateOnly), (false, Layout::Full)] {
            read.packed = packed;
            check(device, dtype, layout, |q, k, v, p| {
                read.attention(q, k, v, p)
            })?;
        }
        Ok(())
    }
    #[test]
    fn dense_reference() -> Result<()> {
        check_layout(&Device::Cpu, DType::F32)
    }
    #[cfg(feature = "metal")]
    #[test]
    fn metal_dense_reference() -> Result<()> {
        check_layout(&Device::new_metal(0)?, DType::F16)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_dense_reference() -> Result<()> {
        check_layout(&Device::new_cuda(0)?, DType::F16)
    }
}

#[cfg(test)]
mod external_conformance {
    use super::*;
    use crate::{
        device_map::DummyDeviceMapper, layers::Activation, models::mistral,
        paged_attention::AttentionImplementation, pipeline::NormalLoadingMetadata,
    };
    use candle_core::{safetensors::load_buffer, DType, Device};
    use mistralrs_quant::ShardedSafeTensors;
    use std::sync::Arc;

    const FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/nemotron.safetensors");
    const LENGTH: u32 = 11;
    const STATE: usize = 4;
    const SPLIT: u32 = 7;
    const TOLERANCE: f32 = 3e-5;

    #[test]
    fn transformers_logits() -> Result<()> {
        check_logits(Device::Cpu)
    }
    #[cfg(feature = "metal")]
    #[test]
    fn metal_transformers_logits() -> Result<()> {
        check_logits(Device::new_metal(0)?)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_transformers_logits() -> Result<()> {
        check_logits(Device::new_cuda(0)?)
    }
    fn fixture(
        device: Device,
    ) -> Result<(mistral::Model, std::collections::HashMap<String, Tensor>)> {
        let data = load_buffer(FIXTURE, &Device::Cpu)?;
        let cfg = mistral::Config {
            hidden_act: Activation::Silu,
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.,
            ..Default::default()
        };
        let vb = ShardedSafeTensors::wrap(data.clone(), DType::F32, device.clone());
        let metadata = NormalLoadingMetadata {
            mapper: Box::new(DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            loading_isq: false,
            real_device: device,
            multi_progress: Arc::new(indicatif::MultiProgress::new()),
            matformer_slicing_config: None,
            rope_pairing: None,
        };
        let model = mistral::Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)?;
        Ok((model, data))
    }

    fn check_logits(device: Device) -> Result<()> {
        let (model, data) = fixture(device)?;
        for packed in [false, true, false] {
            let mut read = Read {
                ids: (0..LENGTH).collect(),
                positions: (0..LENGTH).collect(),
                marks: vec![LENGTH - 1],
                state: STATE,
                packed,
            };
            if packed {
                read.marks.insert(0, SPLIT - 1);
                for pos in &mut read.positions[SPLIT as usize..] {
                    *pos -= SPLIT - u32::try_from(STATE).unwrap();
                }
            }
            let logits =
                model.decision_logits(&read.ids, &read.positions, &read.marks, |q, k, v, p| {
                    read.attention(q, k, v, p)
                })?;
            let expected = &data[if packed { "packed" } else { "single" }];
            crate::external_conformance::compare(
                &logits,
                expected,
                if packed { "packed" } else { "single" },
                TOLERANCE,
            )?;
        }
        Ok(())
    }

    fn check_batch(device: Device) -> anyhow::Result<()> {
        use crate::{
            external_conformance::decision::Case, models::batch_invariance::check_decisions,
        };
        let (model, _) = fixture(device)?;
        let state = (0..u32::try_from(STATE)?).collect::<Vec<_>>();
        check_decisions(
            |cases| {
                let sources = cases.iter().map(|case| case.question()).collect::<Vec<_>>();
                let questions = cases
                    .iter()
                    .zip(&sources)
                    .map(|(case, source)| Question {
                        name: "fixture",
                        source,
                        temperature: 1.,
                        candidates: vec![],
                        ids: match case {
                            Case::Predicate => vec![4, 5, 6],
                            Case::Choice => vec![7, 8, 9, 10],
                            Case::Score => vec![11, 12, 13, 14, 15],
                        },
                    })
                    .collect::<Vec<_>>();
                // A singleton must use the same isolated-state mask as a packed group.
                let read = Read::new(&state, &questions, true)?;
                let logits = model.decision_logits(
                    &read.ids,
                    &read.positions,
                    &read.marks,
                    |q, k, v, p| read.attention(q, k, v, p),
                )?;
                Ok(logits.to_device(&Device::Cpu)?.to_vec2::<f32>()?)
            },
            |a, b| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= TOLERANCE),
        )
    }
    #[test]
    fn packed_batch_invariance() -> anyhow::Result<()> {
        check_batch(Device::Cpu)
    }
    #[cfg(feature = "metal")]
    #[test]
    fn metal_packed_batch_invariance() -> anyhow::Result<()> {
        check_batch(Device::new_metal(0)?)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_packed_batch_invariance() -> anyhow::Result<()> {
        check_batch(Device::new_cuda(0)?)
    }
}
