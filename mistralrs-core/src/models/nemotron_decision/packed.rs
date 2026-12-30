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
    pub fn new(state: &[u32], questions: &[Question<'_>], packed: bool) -> Self {
        let mut ids = state.to_vec();
        let mut positions = (0..state.len() as u32).collect::<Vec<_>>();
        let mut marks = Vec::new();
        for question in questions {
            ids.extend_from_slice(&question.ids);
            positions.extend(state.len() as u32..(state.len() + question.ids.len()) as u32);
            marks.push(ids.len() as u32 - 1);
        }
        Self {
            ids,
            positions,
            marks,
            state: state.len(),
            packed,
        }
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
