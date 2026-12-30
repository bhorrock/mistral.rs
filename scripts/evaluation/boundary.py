"""Probe for a local crossing of the expected answer probability in rendered reads."""

import argparse
import itertools
import json
import math
from contextlib import nullcontext
from pathlib import Path

from scripts.bench_nvfp4_serving import DEFAULT_SEED, append_json, write_json

from .context import CALIBRATION_WORDS, POSITIONS, retrieval
from .core import Client
from .devices import inventory, server
from .nemotron import REVISION

ORIGINAL = 16384
ANCHOR = 32768
TIMEOUT = 1800
DEFAULT_STEP = 1024


def describe(row):
    answer = row["answers"]["color"]
    p = answer["probabilities"]
    expected = row["labels"]["color"]
    ranked = sorted(p.values(), reverse=True)
    return {
        "correct": answer["choice"] == expected,
        "expected_probability": p[expected],
        "confidence": answer["confidence"],
        "margin": ranked[0] - ranked[1],
        "entropy_bits": -sum(v * math.log2(v) for v in p.values() if v),
    }


def probe(client, args, observe):
    def case(target, words):
        return retrieval(
            target,
            args.position,
            words,
            args.seed,
            anchor=ANCHOR,
            evidence_position=args.pair,
        )

    calibration = client.run(case(ANCHOR, CALIBRATION_WORDS), 1)
    overhead = calibration["tokens"] - CALIBRATION_WORDS

    def read(target):
        words = target - overhead
        if words < CALIBRATION_WORDS:
            raise ValueError("Target shorter than template")
        prompt = case(target, words)
        row = client.run(prompt, 1)
        if row["tokens"] != target:
            raise ValueError(f"Expected {target} rendered tokens, got {row['tokens']}")
        row.update(describe(row), target=target, words=words, position=args.position)
        observe(row)
        return row

    return read


def search(read, rows, targets, threshold, resolution):
    def run(n):
        if n not in rows:
            rows[n] = read(n)

    for n in targets:
        run(n)

    def crossings():
        lengths = sorted(rows)
        return [
            (a, b)
            for a, b in itertools.pairwise(lengths)
            if (rows[a]["expected_probability"] >= threshold)
            != (rows[b]["expected_probability"] >= threshold)
        ]

    if resolution:
        while True:
            interval = next(
                ((a, b) for a, b in crossings() if b - a > resolution), None
            )
            if interval is None:
                break
            run(sum(interval) // 2)
    return [
        {
            "left": a,
            "right": b,
            "direction": "drop"
            if rows[a]["expected_probability"] >= threshold
            else "recovery",
        }
        for a, b in crossings()
    ]


def validate_cached(args, row):
    n = row["target"]
    case = retrieval(
        n,
        args.position,
        row["words"],
        args.seed,
        anchor=ANCHOR,
        evidence_position=args.pair,
    )
    if (
        row["tokens"] != n
        or row["request_hash"] != case.fingerprint(1)
        or row["labels"] != case.labels
        or row["set_size"] != 1
    ):
        raise ValueError(f"Saved input does not match controlled request at {n}")
    row.update(describe(row))
    return row


def original(args, meta):
    data = json.loads(args.original.read_text())
    if (
        not data["complete"]
        or data["isq"] != "none"
        or data["dtype"] != args.dtype
        or data["revision"] != REVISION
        or data["family"] != "nemotron"
        or data["hardware"]["backend"] != args.backend
        or data["server"]["build"] != meta["build"]
    ):
        raise ValueError(
            "Original run uses a different server build, backend or checkpoint"
        )
    matches = [
        r
        for r in data["context"]
        if r["target"] == ANCHOR and r["position"] == args.position
    ]
    if len(matches) != 1:
        raise ValueError("Expected a single matching 32K observation")
    return validate_cached(args, matches[0])


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "revision": REVISION,
        "backend": args.backend,
        "position": args.position,
        "pair": args.pair,
        "seed": args.seed,
        "anchor": ANCHOR,
        "dtype": args.dtype,
        "weights": str(args.weights),
        "url": args.url,
    }
    settings = args.output / "settings.json"
    if settings.exists() and json.loads(settings.read_text()) != config:
        raise ValueError("Use a fresh output directory for changed settings")
    write_json(settings, config)
    log = args.output / "observations.jsonl"
    rows = {}
    if log.exists():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            rows[row["target"]] = validate_cached(args, row)
    log_path = args.output / f"server-{len(list(args.output.glob('server-*.log')))}.log"
    lifecycle = (
        nullcontext((Client(args.url, timeout=args.timeout), None))
        if args.url
        else server(args, "none", log_path, args.timeout)
    )
    with lifecycle as (client, _), log.open("a") as out:
        meta = inventory(client, args.backend)
        if meta["max_model_len"] and meta["max_model_len"] < max(args.targets):
            raise ValueError("Server context limit too short")
        metadata = args.output / "server.json"
        if rows and json.loads(metadata.read_text())["build"] != meta["build"]:
            raise ValueError("Server build changed during resume")
        write_json(metadata, meta)

        def record(row):
            append_json(out, row)
            print(
                f"{row['tokens']:6d}  P(expected)={row['expected_probability']:.6f}  confidence={row['confidence']:.6f}  correct={row['correct']}  {row['seconds']:.1f}s",
                flush=True,
            )

        if args.original and ANCHOR not in rows:
            rows[ANCHOR] = original(args, meta)
            rows[ANCHOR]["source"] = "original"
            record(rows[ANCHOR])
        read = probe(client, args, record)
        intervals = search(read, rows, args.targets, args.threshold, args.resolution)
    summary = {
        "settings": config,
        "threshold": args.threshold,
        "intervals": intervals,
        "lengths": sorted(rows),
    }
    write_json(args.output / "boundary.json", summary)
    print(json.dumps(summary, indent=2))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--original",
        type=Path,
        help="Reuse matching 32K results.json from the original run",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--url")
    group.add_argument("--binary", type=Path, default=Path("target/release/mistralrs"))
    p.add_argument("--weights", default="../nemotron-bf16")
    p.add_argument("--backend", choices=["cuda", "metal"], default="cuda")
    p.add_argument("--position", choices=POSITIONS, default="middle")
    p.add_argument("--pair", choices=POSITIONS, default="middle")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--timeout", type=int, default=TIMEOUT)
    p.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=[ORIGINAL, ORIGINAL + 1, 24576, ANCHOR],
    )
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--resolution", type=int, default=DEFAULT_STEP)
    p.set_defaults(limit=ANCHOR, dtype="f16")
    args = p.parse_args()
    if (
        not 0 < args.threshold < 1
        or args.resolution < 0
        or min(args.targets) < 1
        or max(args.targets) > ANCHOR
        or args.timeout <= 0
    ):
        p.error("Invalid threshold, resolution, length or timeout")
    return args


if __name__ == "__main__":
    main(arguments())
