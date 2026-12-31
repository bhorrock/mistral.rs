import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_metal as runner


class MetalRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="metal runner ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def invoke(self):
        args = [
            "run_metal.py",
            "--repo",
            str(self.root),
            "--output",
            str(self.root),
            "--mode",
            "both",
        ]
        with (
            patch.object(sys, "argv", args),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            status = runner.main()
        (report,) = self.root.glob("*/results.json")
        return status, json.loads(report.read_text())

    def test_missing_device_stops_before_build(self):
        unavailable = subprocess.CompletedProcess([], 2, "No Metal device", "")
        with (
            patch.object(subprocess, "run", return_value=unavailable),
            patch.object(runner, "plan") as plan,
        ):
            code, data = self.invoke()
        plan.assert_not_called()
        self.assertEqual(code, 1)
        self.assertEqual(data["status"], "failed")
        self.assertIn("No Metal device", data["error"])

    def test_both_modes_use_same_tree_and_serial_tests(self):
        gpu = subprocess.CompletedProcess([], 0, "Test GPU", "")
        with (
            patch.object(subprocess, "run", return_value=gpu),
            patch.object(runner, "output", return_value="test"),
            patch.object(subprocess, "call", return_value=0),
            patch.object(runner, "snapshot") as export,
            patch.object(runner, "run_tests", return_value=runner.SINKS) as run,
        ):
            code, data = self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(data["tree"], runner.PR_TREE)
        self.assertEqual(export.call_count, 1)
        self.assertEqual(
            [call.args[2]["MISTRALRS_METAL_PRECOMPILE"] for call in run.call_args_list], ["1", "0"]
        )
        for call in run.call_args_list:
            self.assertIn("--test-threads=1", call.args[0][0])
            self.assertEqual(call.args[2]["CARGO_TARGET_DIR"], str(self.root.resolve() / "target"))
        self.assertEqual(set(data["runs"]), {"precompiled", "runtime"})

    def test_empty_partial_duplicate_and_wrong_names_fail(self):
        for names in [[], ["a"], ["a", "a"], ["a", "c"], ["a", "b", "c"]]:
            with self.subTest(names=names), self.assertRaises(RuntimeError):
                runner.verify(["a", "b"], names)

    def test_multiple_logs_and_failed_cargo(self):
        def command(line, status=0):
            return [sys.executable, "-c", f"print({line!r}); raise SystemExit({status})"]

        log = self.root / "output.log"
        with contextlib.redirect_stdout(io.StringIO()):
            names = runner.run_tests(
                [command("test a ... ok"), command("test b ... ok")], self.root, None, log
            )
            runner.verify(["b", "a"], names)
            self.assertIn("test a ... ok", log.read_text())
            with self.assertRaisesRegex(RuntimeError, "101"):
                runner.run_tests([command("test a ... ok", 101)], self.root, None, log)
