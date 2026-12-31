import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.bench_nvfp4_serving import DEFAULT_SEED

from .boundary import ANCHOR, ORIGINAL, describe, probe, search, transitions
from .context import POSITIONS, retrieval


class Boundary(unittest.TestCase):
    def test_managed_cuda_launch(self):
        from .boundary import arguments, main

        with (
            tempfile.TemporaryDirectory() as root,
            patch("sys.argv", ["boundary", "--backend", "cuda", "--output", root]),
            patch("socket.socket") as sock,
            patch("subprocess.Popen") as launch,
        ):
            sock.return_value.__enter__.return_value.getsockname.return_value = (
                "127.0.0.1",
                1234,
            )
            launch.return_value.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "Server exited"):
                main(arguments())
            cmd = launch.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--max-model-len") + 1], str(ANCHOR))
            self.assertEqual(cmd[cmd.index("--dtype") + 1], "f16")
            self.assertNotIn("--isq", cmd)
            self.assertNotIn("--cpu", cmd)

    def test_anchored_filler(self):
        def controlled(n, position):
            return retrieval(
                n,
                position,
                n - 164,
                DEFAULT_SEED,
                anchor=ANCHOR,
                evidence_position="middle",
            )

        old = retrieval(ANCHOR, "middle", ANCHOR - 164, DEFAULT_SEED)
        self.assertEqual(old, controlled(ANCHOR, "middle"))
        evidence = "Case Orion has color red. Case Vega has color blue."

        def filler(n, pos):
            case = controlled(n, pos)
            self.assertEqual(case.labels, {"color": "red"})
            text = case.state["records"]
            self.assertIn(evidence, text)
            return text.replace(evidence, "").split()

        full = filler(ANCHOR, "middle")
        for position in POSITIONS:
            words = filler(ORIGINAL, position)
            self.assertEqual(words[:-8], full[: len(words) - 8])
            self.assertEqual(words[-8:], full[-8:])

    def test_single_crossing(self):
        rows = {}

        def read(n):
            return {"expected_probability": float(n <= ORIGINAL)}

        self.assertEqual(
            search(read, rows, [ORIGINAL, ANCHOR], 0.5, 1),
            [{"left": ORIGINAL, "right": ORIGINAL + 1, "direction": "drop"}],
        )
        self.assertLessEqual(len(rows), 16)
        self.assertEqual(
            len(search(lambda _: self.fail("duplicate"), rows, [ORIGINAL], 0.5, 1)), 1
        )

    def test_recovery(self):
        def read(n):
            return {"expected_probability": float(n < 10 or n >= 15)}

        intervals = search(read, {}, [8, 12, 18], 0.5, 1)
        self.assertEqual(
            [(x["right"], x["direction"]) for x in intervals],
            [(10, "drop"), (15, "recovery")],
        )
        self.assertEqual(search(read, {}, [8, 18], 0.5, 0), [])

    def test_weak_recovery(self):
        rows = {
            10: {"expected_probability": 0.99, "correct": True},
            11: {"expected_probability": 0.2, "correct": False},
            12: {"expected_probability": 0.42, "correct": True},
        }
        self.assertEqual(len(search(None, rows, [], 0.5, 0)), 1)
        choices = transitions(rows, lambda row: row["correct"])
        self.assertEqual([c["direction"] for c in choices], ["drop", "recovery"])

    def test_entropy(self):
        answer = {
            "confidence": 0,
            "choice": "red",
            "probabilities": dict.fromkeys("abcd", 0.25),
        }
        metrics = describe({"answers": {"color": answer}, "labels": {"color": "a"}})
        self.assertEqual(metrics["entropy_bits"], 2)
        self.assertEqual(metrics["margin"], 0)
        self.assertFalse(metrics["correct"])

    def test_wrong_token_count(self):
        fake = SimpleNamespace(run=lambda *_: {"tokens": 172})
        args = SimpleNamespace(seed=DEFAULT_SEED, position="middle", pair="middle")
        with self.assertRaisesRegex(ValueError, "rendered tokens"):
            probe(fake, args, self.fail)(ORIGINAL)

    def test_reuse_original(self):
        import json
        from pathlib import Path

        from .boundary import REVISION, original

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "results.json"
            args = SimpleNamespace(
                original=path,
                position="middle",
                pair="middle",
                backend="cuda",
                dtype="f16",
                seed=DEFAULT_SEED,
            )
            case = retrieval(ANCHOR, "middle", ANCHOR - 164, DEFAULT_SEED)
            row = {
                "target": ANCHOR,
                "position": "middle",
                "words": ANCHOR - 164,
                "tokens": ANCHOR,
                "labels": case.labels,
                "set_size": 1,
                "request_hash": case.fingerprint(1),
                "answers": {
                    "color": {
                        "choice": "green",
                        "confidence": 0.1,
                        "probabilities": {
                            "red": 0.2,
                            "green": 0.3,
                            "yellow": 0.25,
                            "blue": 0.25,
                        },
                    }
                },
            }
            meta = {"build": {"git_revision": "fixture"}}
            data = {
                "complete": True,
                "isq": "none",
                "dtype": "f16",
                "revision": REVISION,
                "family": "nemotron",
                "hardware": {"backend": "cuda"},
                "server": meta,
                "context": [row],
            }
            path.write_text(json.dumps(data))
            self.assertAlmostEqual(original(args, meta)["expected_probability"], 0.2)
            with self.assertRaises(ValueError):
                original(args, {"build": {"git_revision": "other"}})
            args.seed += 1
            with self.assertRaises(ValueError):
                original(args, meta)

    def test_adjacent_positions(self):
        def words(target):
            case = retrieval(
                target, "middle", target - 164, DEFAULT_SEED, anchor=ANCHOR
            )
            return case.state["records"].split()

        low, high = words(ORIGINAL), words(ORIGINAL + 1)
        self.assertEqual(low[:-8], high[:-9])
        self.assertEqual(low[-8:], high[-8:])
