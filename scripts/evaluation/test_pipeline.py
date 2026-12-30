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
