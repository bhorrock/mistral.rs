import unittest

from .nemotron import REFERENCE, check


class Reference(unittest.TestCase):
    def test_fp32(self):
        for size, (tokens, refund, cancel, urgency) in REFERENCE.items():
            answers = {
                "intent": {"choice": "refund", "probabilities": {"refund": refund}},
                "cancel": {"noul": cancel},
                "urgency": {
                    "probabilities": {str(i): v for i, v in enumerate(urgency)}
                },
            }
            row = {"answers": answers, "tokens": tokens, "set_size": size}
            check(row)
            with self.assertRaises(ValueError):
                check(dict(row, tokens=1))

    def test_adjusted_confidence(self):
        from .nemotron import confidence

        choice = {
            "choice": "a",
            "probabilities": {"a": 0.75, "b": 0.25},
            "confidence": 0.5,
        }
        score = {
            "score": 1.2,
            "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3},
            "confidence": 0.4,
        }
        confidence({"answers": {"a": choice, "b": score}})
        with self.assertRaises(ValueError):
            confidence({"answers": {"b": dict(score, confidence=0.6)}})
