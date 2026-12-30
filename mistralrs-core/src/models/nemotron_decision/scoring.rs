use super::prompt::Question;
use crate::decision::{DecisionAnswer, DecisionQuestion};
use anyhow::{ensure, Result};

impl Question<'_> {
    // Candidate indices are bounded by the checkpoint label table.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn answer(&self, logits: &[f32]) -> Result<DecisionAnswer> {
        let mut p = self
            .candidates
            .iter()
            .map(|&id| f64::from(logits[id as usize]))
            .collect::<Vec<_>>();
        ensure!(
            p.iter().all(|x| x.is_finite()),
            "Non-finite decision logits"
        );
        let best = (1..p.len()).fold(0, |i, j| if p[j] > p[i] { j } else { i });
        let max = p[best];
        for x in &mut p {
            *x = ((*x - max) / self.temperature).exp();
        }
        let total = p.iter().sum::<f64>();
        for x in &mut p {
            *x /= total;
        }
        let n = p.len() as f64;
        Ok(match self.source {
            DecisionQuestion::Noul { .. } => DecisionAnswer::Noul { noul: p[1] },
            DecisionQuestion::Choice { criteria, .. } => DecisionAnswer::Choice {
                choice: Some(criteria.get_index(best).unwrap().0.clone()),
                choices: None,
                confidence: Some(((p[best] - 1. / n) / (1. - 1. / n)).max(0.)),
                probabilities: criteria.keys().cloned().zip(p).collect(),
            },
            DecisionQuestion::Score { criteria, .. } => {
                let distance = p
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * i.abs_diff(best) as f64)
                    .sum::<f64>();
                let uniform = (0..p.len())
                    .map(|i| (i as f64 - (n - 1.) / 2.).abs())
                    .sum::<f64>()
                    / n;
                let levels = (0..p.len()).map(|i| i.to_string());
                DecisionAnswer::Score {
                    score: p.iter().enumerate().map(|(i, v)| i as f64 * v).sum(),
                    confidence: (1. - distance / uniform).max(0.),
                    probabilities: levels.clone().zip(p).collect(),
                    legend: levels.zip(criteria.iter().cloned()).collect(),
                }
            }
            _ => unreachable!(),
        })
    }
}

#[cfg(test)]
mod decision_conformance {
    use super::*;
    use crate::external_conformance::decision::{Confidence, CASES, TEMPERATURE};
    const DISTRACTOR: f32 = 999.;
    #[test]
    fn candidate_only_answers() -> Result<()> {
        for case in CASES {
            let source = case.question();
            let weights = case.logits();
            let candidates = vec![3, 0, 2][..weights.len()].to_vec();
            let mut logits = [DISTRACTOR; 4];
            for (&id, value) in candidates.iter().zip(weights) {
                logits[id as usize] = value;
            }
            let q = Question {
                name: "test",
                source: &source,
                ids: vec![],
                candidates,
                temperature: TEMPERATURE.into(),
            };
            case.check(&q.answer(&logits)?, Confidence::Adjusted);
        }
        Ok(())
    }
}
