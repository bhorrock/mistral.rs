import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from .__main__ import arguments, main
from .results import load


def reply(payload):
    return BytesIO(json.dumps(payload).encode())


def fake_server(request, timeout):
    if isinstance(request, str):
        if request.endswith("/v1/models"):
            return reply({"data": [{"id": "default", "max_model_len": 4096}]})
        return reply({"build": {"metal": True}, "devices": [{"kind": "metal"}]})
    body = json.loads(request.data)
    answers = {}
    for name, q in body["questions"].items():
        kind = q["type"]
        if kind == "noul":
            answers[name] = {"type": kind, "noul": 0.7}
        elif kind == "choice":
            choices = q["criteria"]
            answers[name] = {
                "type": kind,
                "choice": next(iter(choices)),
                "confidence": 1 / len(choices),
                "probabilities": dict.fromkeys(choices, 1 / len(choices)),
            }
        else:
            answers[name] = {
                "type": kind,
                "score": 1.0,
                "confidence": 0.6,
                "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2},
                "legend": {"0": "low", "1": "medium", "2": "high"},
            }
    return reply(
        {
            "answers": answers,
            "model": "fixture",
            "usage": {"input_tokens": 120, "output_tokens": 0},
        }
    )


class Pipeline(unittest.TestCase):
    def run_suite(self, path):
        args = [
            "evaluation",
            "run",
            "--url",
            "http://localhost:1234",
            "--revision",
            "fixture",
            "--family",
            "d1",
            "--backend",
            "metal",
            "--output",
            str(path),
            "--questions",
            "1",
            "3",
            "--workers",
            "2",
            "--limit-cases",
            "2",
        ]
        with (
            patch.object(sys, "argv", args),
            patch(
                "scripts.evaluation.__main__.hardware",
                return_value={"backend": "metal"},
            ),
        ):
            return main(arguments())

    @patch("scripts.evaluation.core.urlopen", fake_server)
    @patch("scripts.evaluation.devices.urlopen", fake_server)
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "evaluation"
            self.assertEqual(self.run_suite(folder), 0)
            results = folder / "none" / "results.json"
            data = load(results)
            self.assertTrue(data["complete"])
            self.assertEqual(len(data["rows"]), 4)
            self.assertEqual(len(data["serving"]), 3)
            self.assertIn("Peak confidence", data["checks"])
            self.assertTrue((results.parent / "report.md").exists())
            with self.assertRaises(FileExistsError):
                self.run_suite(folder)

    @patch("scripts.evaluation.devices.urlopen", fake_server)
    @patch("scripts.evaluation.core.urlopen", side_effect=TimeoutError("no response"))
    def test_failure(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "evaluation"
            self.assertEqual(self.run_suite(folder), 1)
            self.assertFalse(load(folder / "none" / "results.json")["complete"])


class Managed(unittest.TestCase):
    @patch("scripts.evaluation.devices.urlopen", fake_server)
    @patch("scripts.evaluation.core.urlopen", fake_server)
    @patch("scripts.evaluation.devices.socket.socket")
    @patch("scripts.evaluation.devices.subprocess.Popen")
    def test_sweep(self, launch, sock):
        launch.return_value.poll.return_value = None
        launch.return_value.pid = 0
        sock.return_value.__enter__.return_value.getsockname.return_value = (
            "127.0.0.1",
            1234,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            args = [
                "evaluation",
                "run",
                "--binary",
                "server",
                "--weights",
                "model",
                "--revision",
                "fixture",
                "--family",
                "d1",
                "--backend",
                "metal",
                "--output",
                str(path),
                "--questions",
                "3",
                "--limit-cases",
                "1",
                "--isq",
                "none",
                "q8_0",
            ]
            with (
                patch.object(sys, "argv", args),
                patch(
                    "scripts.evaluation.__main__.hardware",
                    return_value={"backend": "metal"},
                ),
                patch(
                    "scripts.evaluation.__main__.subprocess.check_output",
                    return_value="rev",
                ),
            ):
                self.assertEqual(main(arguments()), 0)
            self.assertNotIn("--isq", launch.call_args_list[0].args[0])
            self.assertEqual(launch.call_args_list[1].args[0][-2:], ["--isq", "q8_0"])
            self.assertEqual(launch.return_value.terminate.call_count, 2)
            data = load(path / "q8_0" / "results.json")
            self.assertEqual(data["comparison"]["drift"]["1"]["probability_max"], 0)
            self.assertEqual(len(data["comparison"]["serving_ratios"]), 2)
