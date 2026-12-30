import unittest
from unittest.mock import patch

from .devices import hardware
from .results import SCHEMA, compare_runs
from .test_core import row


class Portable(unittest.TestCase):
    @patch("subprocess.check_output", return_value="NVIDIA GB10, driver, 12.1, N/A\n")
    def test_spark(self, _):
        self.assertTrue(hardware("cuda")["devices"][0].startswith("NVIDIA GB10"))

    def test_compatibility(self):
        ref = {
            "schema": SCHEMA,
            "revision": "rev",
            "family": "d1",
            "rows": [row()],
            "complete": True,
            "context": [],
        }
        for other in (
            dict(ref, revision="wrong"),
            dict(ref, complete=False),
            dict(ref, family="nemotron"),
        ):
            with self.assertRaises(ValueError):
                compare_runs(ref, other, 0.01, 0.99)
        self.assertFalse(compare_runs(ref, ref, 0, 1)["problems"])
