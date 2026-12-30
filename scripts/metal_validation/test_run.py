"""Report tests run without a Metal device or Rust toolchain."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import run


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.reference = json.loads((run.HERE / "m1-max.json").read_text())
        metadata = {
            "platform": {"chip": "Test device"},
            "before": run.BEFORE,
            "fixed": run.FIXED,
            "exits": {"before": 101, "fixed": 0, "paged": 0},
        }
        self.write("run.json", json.dumps(metadata))
        signals = {
            run.BATCH: "keys=5, expected=-0.5, value=-0.83",
            run.WIDTH: "Error while loading function: sdpa_vector_with_sinks_float_4",
            run.FLINT: "order [0, 1, 2], row 1, token 4, vocab 0, error 0.001",
        }
        self.before = "".join(f"test {name} ... FAILED\n" for name in signals)
        self.before += "".join(
            f"---- {name} stdout ----\n{msg}\n" for name, msg in signals.items()
        )
        self.before += "test result: FAILED. 0 passed; 3 failed; 0 ignored;\n"
        self.write("before.log", self.before)
        self.names = self.reference["passed"]
        self.write("fixed.log", self.success(self.names[:-15]))
        self.write("paged.log", self.success(self.names[-15:]))

    def write(self, filename, text):
        (self.folder / filename).write_text(text)

    @staticmethod
    def success(names):
        return (
            "".join(f"test {name} ... ok\n" for name in names)
            + f"test result: ok. {len(names)} passed; 0 failed; 0 ignored;\n"
        )

    def evaluate(self):
        return run.evaluate(self.folder, self.reference)

    def test_match(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.report(self.folder), 0)
        results = json.loads((self.folder / "results.json").read_text())
        self.assertFalse(results["problems"])
        comparison = (self.folder / "comparison.md").read_text()
        self.assertIn(f"Test device passed {len(self.names)} tests", comparison)
        for signal in self.reference["probes"].values():
            self.assertIn(signal, comparison)

    def test_decision_coverage(self):
        for model, scoring in (
            ("nemotron_decision", "candidate_only_answers"),
            ("lfm3_d1", "calibrated_answers"),
        ):
            names = [name for name in self.names if f"::{model}::" in name]
            for group in (scoring, "backend_equivalence", "batch_invariance"):
                with self.subTest(model=model, group=group):
                    self.assertTrue(any(group in name for name in names))

    def test_unexpected_pre_fix_pass(self):
        log = self.before.replace(f"{run.BATCH} ... FAILED", f"{run.BATCH} ... ok")
        self.write(
            "before.log", log.replace("0 passed; 3 failed", "1 passed; 2 failed")
        )
        result = self.evaluate()
        self.assertTrue(result["problems"])
        self.assertEqual(result["probes"][run.BATCH], "passed unexpectedly")
        self.assertFalse(result["differences"])

    def test_build_failure_is_not_reproduction(self):
        self.write("before.log", "error: failed to compile")
        self.assertTrue(self.evaluate()["problems"])

    def test_wrong_failure(self):
        self.write(
            "before.log", self.before.replace("sdpa_vector_with_sinks_float_4", "other")
        )
        self.assertTrue(self.evaluate()["problems"])

    def test_equal_counts_different_tests(self):
        self.write("paged.log", self.success(self.names[-14:] + ["unexpected"]))
        self.assertEqual(
            self.evaluate()["differences"],
            {self.names[-15]: "missing", "unexpected": "ok"},
        )

    def test_duplicate_or_truncated(self):
        for log in [self.success(["duplicate", "duplicate"]), "test a ... ok\n"]:
            with self.assertRaises(ValueError):
                run.parse(log)


if __name__ == "__main__":
    unittest.main()
