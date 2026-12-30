import unittest

from .core import Case, quality, validate

CASE = Case(
    "a", "refund", {"yes": {"type": "noul", "instructions": "Refund?"}}, {"yes": True}
)


def row(p=0.8, size=1):
    return {
        "id": CASE.id,
        "request_hash": CASE.fingerprint(size),
        "set_size": size,
        "labels": CASE.labels,
        "answers": {"yes": {"noul": p}},
        "tokens": 10,
        "seconds": 1,
    }


class Core(unittest.TestCase):
    def test_groups(self):
        result = quality([row(), row(0.3, 3)])
        self.assertAlmostEqual(result["1"]["noul_brier"]["mean"], 0.04)
        self.assertAlmostEqual(
            result["1"]["noul_accuracy"]["wilson95"][0], 0.2065493144
        )
        self.assertEqual(result["3"]["noul_accuracy"]["mean"], 0)

    def test_bad_distribution(self):
        for p in [float("nan"), 1.01, True]:
            with self.assertRaises(ValueError):
                validate(CASE.questions["yes"], {"noul": p})
        with self.assertRaises(ValueError):
            validate(
                {"type": "choice", "criteria": {"a": None, "b": None}},
                {
                    "choice": "a",
                    "confidence": 0.9,
                    "probabilities": {"a": 0.2, "b": 0.7},
                },
            )

    def test_score(self):
        q = {"type": "score", "criteria": ["low", "high"]}
        a = {
            "score": 0.75,
            "legend": {"0": "low", "1": "high"},
            "probabilities": {"0": 0.25, "1": 0.75},
            "confidence": 0.75,
        }
        validate(q, a)
        with self.assertRaises(ValueError):
            validate(q, dict(a, score=0.5))


class Regression(unittest.TestCase):
    def test_coverage(self):
        from .corpus import regression

        cases = regression()
        self.assertEqual(len({case.fingerprint(1) for case in cases}), 54)
        self.assertEqual(len({tuple(case.labels.values()) for case in cases}), 18)
