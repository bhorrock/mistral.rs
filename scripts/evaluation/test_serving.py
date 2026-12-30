import unittest
from unittest.mock import patch

from .serving import matrix, memory
from .test_core import CASE, row


class Fake:
    def run(self, case, size):
        return dict(
            row(size=size),
            labels=case.labels,
            answers={k: {"noul": 0.8} for k in case.questions},
        )


class Serving(unittest.TestCase):
    def test_matrix(self):
        results = list(matrix(Fake(), CASE, [1, 4], [1, 2], 2))
        self.assertEqual(len(results), 6)
        self.assertEqual(results[-1]["requests"], 4)
        self.assertEqual(results[-1]["probability_max"], 0)
        self.assertAlmostEqual(
            results[-1]["decisions_s"], 4 * results[-1]["requests_s"]
        )

    @patch("subprocess.check_output", side_effect=["2048", "321, 40\n123, 80\n"])
    def test_memory(self, _):
        self.assertEqual(memory(123, "cuda"), {"rss_mib": 2, "gpu_mib": 80})
