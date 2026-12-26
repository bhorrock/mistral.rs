//! Tiny models checked against Transformers. Regenerate with scripts/generate_transformers_reference.py.
use std::{collections::HashMap, path::PathBuf, sync::Arc};

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use crate::{
    device_map::DummyDeviceMapper,
    kv_cache::cpu_kv_f16,
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, NormalLoadingMetadata,
        NormalModel,
    },
    NormalLoaderType,
};

const F32_TOLERANCE: f32 = 1e-4;
// The CPU KV cache is f16 where the hardware is fast at it.
const F16_CACHE_TOLERANCE: f32 = 1e-2;
const PAD_TOKEN: u32 = 0;

struct Case {
    prompt_len: usize,
    // The prompt followed by the tokens Transformers picked greedily.
    tokens: Vec<u32>,
    // One row per token.
    logits: Tensor,
}

struct Fixture {
    dir: PathBuf,
    loader: NormalLoaderType,
    cases: Vec<Case>,
}

impl Fixture {
    fn open(name: &str, loader: NormalLoaderType) -> Result<Self> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/transformers")
            .join(name);
        let tensors =
            candle_core::safetensors::load(dir.join("reference.safetensors"), &Device::Cpu)?;
        let mut cases = Vec::new();
        while let Some(prompt) = tensors.get(&format!("{}.prompt", cases.len())) {
            let index = cases.len();
            cases.push(Case {
                prompt_len: prompt.dim(0)?,
                tokens: tensors[&format!("{index}.tokens")]
                    .to_dtype(DType::U32)?
                    .to_vec1()?,
                logits: tensors[&format!("{index}.logits")].clone(),
            });
        }
        assert!(!cases.is_empty());
        Ok(Self { dir, loader, cases })
    }

    // The KV cache lives in the model, so every run needs a new one.
    fn model(&self) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let config = std::fs::read_to_string(self.dir.join("config.json"))?;
        let weights = [self.dir.join("model.safetensors")];
        let vb = unsafe {
            mistralrs_quant::ShardedSafeTensors::sharded(
                &weights,
                DType::F32,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
        let metadata = NormalLoadingMetadata {
            mapper: Box::new(DummyDeviceMapper {
                nm_device: Device::Cpu,
            }),
            loading_isq: false,
            real_device: Device::Cpu,
            multi_progress: Arc::new(indicatif::MultiProgress::new()),
            matformer_slicing_config: None,
            rope_pairing: None,
        };
        self.loader
            .loader()
            .load(&config, vb, metadata, AttentionImplementation::Eager)
    }

    fn assert_matches_transformers(&self) -> Result<()> {
        self.check_split("all at once", |tokens| vec![tokens])?;
        self.check_split("one token at a time", |tokens| vec![1; tokens])?;
        self.check_split("uneven chunks", |tokens| {
            let first = tokens / 3;
            vec![first, 1, tokens - first - 1]
        })?;
        self.check_greedy()?;
        self.check_batched_decode()?;
        self.check_padded_prefill()
    }

    fn check_split(&self, name: &str, split: fn(usize) -> Vec<usize>) -> Result<()> {
        for (index, case) in self.cases.iter().enumerate() {
            let model = self.model()?;
            let mut offset = 0;
            for len in split(case.tokens.len()) {
                let end = offset + len;
                let logits = forward(&*model, &[&case.tokens[offset..end]], offset, &[(0, len)])?;
                let expected = case.logits.narrow(0, offset, len)?;
                assert_close(&logits.squeeze(0)?, &expected, &format!("{name}, {index}"))?;
                offset = end;
            }
            assert_eq!(offset, case.tokens.len());
        }
        Ok(())
    }

    fn check_greedy(&self) -> Result<()> {
        for (index, case) in self.cases.iter().enumerate() {
            let model = self.model()?;
            let mut tokens = case.tokens[..case.prompt_len].to_vec();
            let mut offset = 0;
            while tokens.len() < case.tokens.len() {
                let input = &tokens[offset..];
                let last = (input.len() - 1, 1);
                let logits = forward(&*model, &[input], offset, &[last])?;
                offset = tokens.len();
                tokens.push(logits.flatten_all()?.argmax(0)?.to_scalar()?);
            }
            assert_eq!(tokens, case.tokens, "greedy, {index}");
        }
        Ok(())
    }

    fn check_batched_decode(&self) -> Result<()> {
        let mut groups = HashMap::<usize, Vec<&Case>>::new();
        for case in &self.cases {
            groups.entry(case.prompt_len).or_default().push(case);
        }
        groups.retain(|_, cases| cases.len() > 1);
        assert!(!groups.is_empty());
        for (prompt_len, cases) in groups {
            let model = self.model()?;
            let mut offset = 0;
            let decode_steps = cases[0].tokens.len() - prompt_len;
            for len in std::iter::once(prompt_len).chain(std::iter::repeat_n(1, decode_steps)) {
                let rows = cases
                    .iter()
                    .map(|case| &case.tokens[offset..offset + len])
                    .collect::<Vec<_>>();
                let logits = forward(&*model, &rows, offset, &vec![(0, len); rows.len()])?;
                for (row, case) in cases.iter().enumerate() {
                    let expected = case.logits.narrow(0, offset, len)?;
                    assert_close(&logits.get(row)?, &expected, &format!("batch row {row}"))?;
                }
                offset += len;
            }
        }
        Ok(())
    }

    fn check_padded_prefill(&self) -> Result<()> {
        let width = self.cases.iter().map(|case| case.tokens.len()).max();
        let width = width.expect("cases");
        let padded = self
            .cases
            .iter()
            .map(|case| {
                let mut tokens = case.tokens.clone();
                tokens.resize(width, PAD_TOKEN);
                tokens
            })
            .collect::<Vec<_>>();
        let rows = padded.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let last = self
            .cases
            .iter()
            .map(|case| (case.tokens.len() - 1, 1))
            .collect::<Vec<_>>();
        let logits = forward(&*self.model()?, &rows, 0, &last)?;
        for (row, case) in self.cases.iter().enumerate() {
            let expected = case.logits.narrow(0, case.tokens.len() - 1, 1)?;
            assert_close(&logits.get(row)?, &expected, &format!("padded row {row}"))?;
        }
        Ok(())
    }
}

fn forward(
    model: &dyn NormalModel,
    rows: &[&[u32]],
    offset: usize,
    context_lens: &[(usize, usize)],
) -> Result<Tensor> {
    let input = Tensor::new(rows.to_vec(), &Device::Cpu)?;
    let offsets = vec![offset; rows.len()];
    let positions = vec![offset + rows[0].len(); rows.len()];
    let flash_params = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, context_lens, &positions, None, &flash_params);
    Ok(model.forward(&input, &mut ctx)?)
}

fn assert_close(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims(), "{name}");
    let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
    let tolerance = if cpu_kv_f16() {
        F16_CACHE_TOLERANCE
    } else {
        F32_TOLERANCE
    };
    assert!(error < tolerance, "{name}: max logit difference {error}");
    Ok(())
}

#[test]
fn minicpm5_matches_transformers() -> Result<()> {
    Fixture::open("minicpm5", NormalLoaderType::Llama)?.assert_matches_transformers()
}

#[test]
fn llama3_matches_transformers() -> Result<()> {
    Fixture::open("llama3", NormalLoaderType::Llama)?.assert_matches_transformers()
}
