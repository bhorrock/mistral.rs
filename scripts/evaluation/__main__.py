"""Run from the repository root with python3 -m scripts.evaluation."""

import argparse
import json
import re
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

from scripts.bench_nvfp4_serving import append_json, utc_now, write_json

from . import d1, nemotron
from .context import sweep
from .core import DEFAULT_TIMEOUT, Client, corpus, quality
from .corpus import examples, regression
from .devices import hardware, inventory, server
from .results import SCHEMA, compare_runs, load, save
from .serving import matrix, monitor

DEFAULT_SEED = 20260904
DEFAULT_LIMIT = 4096


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected positive integer")
    return n


def fraction(value):
    n = float(value)
    if not 0 <= n <= 1:
        raise argparse.ArgumentTypeError("Expected number between zero and one")
    return n


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run", help="Evaluate an existing server or launch a precision sweep"
    )
    diff = sub.add_parser("compare", help="Compare two portable results.json files")
    for p in (run, diff):
        p.add_argument("--max-error", type=fraction, default=1.0)
        p.add_argument("--min-agreement", type=fraction, default=0.0)
        p.add_argument("--reference", type=Path, required=p is diff)
    diff.add_argument("candidate", type=Path)
    run.add_argument("--family", required=True, choices=["nemotron", "d1"])
    run.add_argument("--revision", required=True)
    run.add_argument("--backend", required=True, choices=["metal", "cuda", "cpu"])
    run.add_argument("--dtype", default="f16", choices=["f16", "bf16", "f32"])
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--url")
    group.add_argument("--binary", type=Path)
    run.add_argument("--pid", type=positive)
    run.add_argument("--weights")
    run.add_argument("--model", default="default")
    run.add_argument("--isq", nargs="+", default=["none"])
    run.add_argument("--output", type=Path, required=True)
    datasets = run.add_mutually_exclusive_group()
    datasets.add_argument("--corpus", type=Path)
    datasets.add_argument("--regression", action="store_true")
    run.add_argument("--limit-cases", type=positive)
    run.add_argument("--sizes", type=positive, nargs="+", default=[1, 3])
    run.add_argument("--context", type=positive, nargs="+", default=[])
    run.add_argument(
        "--limit",
        type=positive,
        default=DEFAULT_LIMIT,
        help="Configured per-read token limit",
    )
    run.add_argument("--questions", type=positive, nargs="+", default=[])
    run.add_argument("--workers", type=positive, nargs="+", default=[1])
    run.add_argument("--repeat", type=positive, default=1)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--timeout", type=positive, default=DEFAULT_TIMEOUT)
    args = parser.parse_args()
    if args.command == "run":
        if args.binary and (args.pid or args.model != "default"):
            parser.error("--pid and --model are only for --url")
        if (
            not args.reference
            and len(args.isq) == 1
            and (args.min_agreement > 0 or (args.max_error < 1 and not args.questions))
        ):
            parser.error("Comparison thresholds require a reference or precision sweep")
        if args.binary and not args.weights:
            parser.error("--binary requires --weights")
        if args.url and len(args.isq) != 1:
            parser.error("An existing server has one precision")
        if any(not re.fullmatch("[a-zA-Z0-9_]+", x) for x in args.isq):
            parser.error("Use explicit ISQ names")
        for values in (
            args.isq,
            args.sizes,
            args.context,
            args.questions,
            args.workers,
        ):
            if len(values) != len(set(values)):
                parser.error("Duplicate sweep values")
        if max(args.context, default=0) > args.limit:
            parser.error("Context exceeds --limit")
        if not args.reference and len(args.isq) > 1 and args.isq[0] != "none":
            parser.error("Start the sweep with none or specify --reference")
    return args


def observe(args, client, cases, result, handle):
    def record(section, row):
        result[section].append(row)
        append_json(handle, {"section": section, "row": row})

    for case in cases:
        for size in args.sizes:
            row = client.run(case, size)
            record("rows", row)
            if args.family == "d1":
                d1.check(row)
            if (
                not args.corpus
                and args.family == "nemotron"
                and case.id == nemotron.REFUND.id
            ):
                if (
                    result["isq"] == "none"
                    and args.revision == nemotron.REVISION
                    and size in nemotron.REFERENCE
                ):
                    nemotron.check(row)
                    result["checks"].append(f"FP32 reference size {size}")
                if size == 3:
                    nemotron.isolation(client, row)
                    result["checks"].append("Packed isolation")
    if args.family == "d1":
        result["checks"].append("Peak confidence")
    result["quality"] = quality(result["rows"])
    for row in sweep(client, args.context, args.seed, args.limit, args.repeat):
        record("context", row)
        if not row["correct"]:
            result["problems"].append(
                f"Wrong retrieval {row['id']} trial {row['trial']}"
            )
    for row in matrix(client, cases[0], args.questions, args.workers, args.repeat):
        record("serving", row)
        if row["probability_max"] > args.max_error:
            result["problems"].append("Serving drift exceeds threshold")


def evaluate(args, precision, cases, device, reference):
    folder = args.output / precision
    folder.mkdir()
    result = {
        "schema": SCHEMA,
        "family": args.family,
        "revision": args.revision,
        "isq": precision,
        "dtype": args.dtype,
        "hardware": device,
        "timestamp": utc_now(),
        "complete": False,
        "rows": [],
        "context": [],
        "serving": [],
        "checks": [],
        "problems": [],
    }
    lifecycle = (
        server(
            args.binary,
            args.weights,
            precision,
            args.dtype,
            args.limit,
            folder / "server.log",
            args.timeout,
        )
        if args.binary
        else nullcontext((Client(args.url, args.model, args.timeout), args.pid))
    )
    started = time.perf_counter()
    try:
        with (
            lifecycle as (client, pid),
            monitor(pid, args.backend) as peaks,
            (folder / "observations.jsonl").open("x") as handle,
        ):
            result["startup_seconds"] = (
                time.perf_counter() - started if args.binary else None
            )
            result["server"] = inventory(client, args.backend)
            result["memory"] = peaks
            observe(args, client, cases, result, handle)
        if len({r["model"] for r in result["rows"] + result["context"]}) != 1:
            raise ValueError("Model changed during evaluation")
        result["complete"] = True
        if reference:
            result["comparison"] = compare_runs(
                reference, result, args.max_error, args.min_agreement
            )
            result["problems"].extend(result["comparison"]["problems"])
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        result["complete"] = False
        result["problems"].append(f"{type(exc).__name__} {exc}")
    save(folder, result)
    print(
        folder, "REVIEW" if result["problems"] else "OK", result["problems"], flush=True
    )
    return result


def main(args):
    ref = load(args.reference) if args.reference else None
    if args.command == "compare":
        diff = compare_runs(
            ref, load(args.candidate), args.max_error, args.min_agreement
        )
        print(json.dumps(diff, indent=2))
        return int(bool(diff["problems"]))
    if args.corpus:
        cases = corpus(args.corpus)
    elif args.regression:
        cases = regression()
    else:
        cases = examples()
        if args.family == "d1":
            cases.insert(0, d1.BILLING)
    cases = cases[: args.limit_cases]
    device = hardware(args.backend)
    args.output.mkdir(parents=True)
    config = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "url"
    }
    config["git"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    write_json(args.output / "settings.json", config)
    failed = False
    for precision in args.isq:
        result = evaluate(args, precision, cases, device, ref)
        failed |= bool(result["problems"])
        if ref is None:
            if not result["complete"]:
                return 1
            ref = result
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(arguments()))
