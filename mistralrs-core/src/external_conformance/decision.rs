use crate::decision::{DecisionAnswer, DecisionQuestion};
use serde_json::json;

const TOLERANCE: f64 = 1e-6;
pub(crate) const TEMPERATURE: f32 = 2.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Case {
    Predicate,
    Choice,
    Score,
}
pub(crate) const CASES: [Case; 3] = [Case::Predicate, Case::Choice, Case::Score];

pub(crate) enum Confidence {
    Peak,
    Adjusted,
}

impl Case {
    pub(crate) fn question(self) -> DecisionQuestion {
        serde_json::from_value(match self{
            Self::Predicate=>json!({"type":"noul","instructions":"Refund requested?"}),
            Self::Choice=>json!({"type":"choice","instructions":"Route","criteria":{"support":null,"billing":null}}),
            Self::Score=>json!({"type":"score","instructions":"Rate urgency","criteria":["low","medium","high"]}),
        }).unwrap()
    }

    // Logits are in false/true, request, or ascending level order.
    pub(crate) fn logits(self) -> Vec<f32> {
        let weights: &[f32] = match self {
            Self::Predicate | Self::Choice => &[1., 3.],
            Self::Score => &[1., 6., 3.],
        };
        weights.iter().map(|x| x.ln() * TEMPERATURE).collect()
    }

    pub(crate) fn check(self, answer: &DecisionAnswer, policy: Confidence) {
        let close = |actual: f64, expected: f64| {
            assert!(
                (actual - expected).abs() < TOLERANCE,
                "{self:?}: expected {expected}, got {actual}"
            )
        };
        match (self, answer) {
            (Self::Predicate, DecisionAnswer::Noul { noul }) => close(*noul, 0.75),
            (
                Self::Choice,
                DecisionAnswer::Choice {
                    choice: Some(winner),
                    choices: None,
                    confidence: Some(confidence),
                    probabilities,
                },
            ) => {
                assert_eq!(winner, "billing");
                assert_eq!(probabilities.len(), 2);
                close(probabilities["support"], 0.25);
                close(probabilities["billing"], 0.75);
                close(
                    *confidence,
                    match policy {
                        Confidence::Peak => 0.75,
                        Confidence::Adjusted => 0.5,
                    },
                );
            }
            (
                Self::Score,
                DecisionAnswer::Score {
                    score,
                    confidence,
                    probabilities,
                    legend,
                },
            ) => {
                assert_eq!(probabilities.len(), 3);
                assert_eq!(
                    serde_json::to_value(legend).unwrap(),
                    json!({"0":"low","1":"medium","2":"high"})
                );
                for (key, p) in [("0", 0.1), ("1", 0.6), ("2", 0.3)] {
                    close(probabilities[key], p);
                }
                close(*score, 1.2);
                close(
                    *confidence,
                    match policy {
                        Confidence::Peak => 0.6,
                        Confidence::Adjusted => 0.4,
                    },
                );
            }
            _ => panic!("unexpected {self:?} answer: {answer:?}"),
        }
    }
}
