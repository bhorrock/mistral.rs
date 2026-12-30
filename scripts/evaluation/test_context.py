import io
import unittest
from urllib.error import HTTPError

from .context import measure, sweep


class Fake:
    def run(self, case, size):
        tokens = len(case.state["records"].split()) + 30
        if tokens > 256:
            msg = f"Decision prompt has {tokens} tokens, exceeding model context length 256"
            raise HTTPError("", 400, "", {}, io.BytesIO(msg.encode()))
        return {
            "tokens": tokens,
            "answers": {"color": {"choice": case.labels["color"]}},
        }


class Context(unittest.TestCase):
    def test_exact(self):
        rows = list(sweep(Fake(), [128, 256], 42, 256, 2))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r["target"] == r["tokens"] for r in rows))
        self.assertTrue(rows[-1]["overflow_rejected"])

    def test_short_or_long(self):
        for n in (10, 257):
            with self.assertRaises((ValueError, HTTPError)):
                measure(Fake(), n, "middle", 1)

    def test_false_boundary(self):
        with self.assertRaises(ValueError):
            measure(Fake(), 128, "end", 4, 128)
