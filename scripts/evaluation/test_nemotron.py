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
