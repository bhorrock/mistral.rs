import unittest

from .quantization import compare, violations
from .test_core import row


class Comparison(unittest.TestCase):
    def test_threshold(self):
        summary = compare([row(), row(0.8, 3)], [row(0.8, 3), row(0.4)])
        self.assertAlmostEqual(summary["1"]["probability_mae"], 0.4)
        self.assertEqual(len(violations(summary, 0.1, 0.9)), 2)
        self.assertEqual(summary["3"]["probability_max"], 0)

    def test_mismatch(self):
        for wrong in (
            [],
            [row(), row()],
            [row(0.8, 2)],
            [dict(row(), tokens=5)],
            [dict(row(), request_hash="changed")],
        ):
            with self.assertRaises(ValueError):
                compare([row()], wrong)

    def test_choices(self):
        def choice(a, b):
            return dict(
                row(),
                answers={
                    "yes": {
                        "choice": "a" if a > b else "b",
                        "confidence": max(a, b),
                        "probabilities": {"a": a, "b": b},
                    }
                },
            )

        stats = compare([choice(0.6, 0.4)], [choice(0.2, 0.8)])["1"]
        self.assertEqual(stats["choice_agreement"], 0)
        self.assertAlmostEqual(stats["confidence_mae"], 0.2)
