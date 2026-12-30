#!/usr/bin/env python3
"""Reproduce Metal sink decode failures and compare the fixed suite with M1 Max."""

import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXED = "b9bae8490f1e2c7f965482afb2d44a8dce39fc7f"
BEFORE = "a6a69b017e22c09d8144e03e7f8f31326a058ea2"
AFQ = "mistralrs-quant/src/afq/ops.rs"
AFQ_SHA256 = "57aa97d57014a96ff52a6db700795d9e96980435ac4e0cd0bbdc6c63f0e3ca38"
RUNTIME = (
    "mistralrs-core/src/attention/backends/sinks.rs",
    "mistralrs-quant/src/metal_kernels/mod.rs",
    "mistralrs-quant/src/metal_kernels/sdpa_with_sinks.metal",
    "mistralrs-quant/src/utils/ops.rs",
)
BATCH = "attention::backends::sinks::tests::metal_sink_decode_reuses_per_head_logits_across_batch_rows"
WIDTH = "attention::backends::sinks::tests::metal_sink_decode_handles_heads_without_vector_kernels"
FLINT = "models::flint::tests::metal_batch_invariance_across_prefill_and_decode"
CARGO = ["cargo", "test", "--locked", "--features", "metal", "--no-fail-fast"]
LIB = ["-p", "mistralrs-core", "-p", "mistralrs-quant", "--lib"]
SERIAL = ["--", "--test-threads=1"]
COMMANDS = {
    "before": CARGO + LIB + SERIAL + ["--exact", BATCH, WIDTH, FLINT],
    "fixed": CARGO
    + LIB
    + SERIAL
    + [
        "--include-ignored",
        "conformance",
        "batch_invariance",
        "backend_equivalence",
        "metal",
    ],
    "paged": CARGO
    + [
        "-p",
        "mistralrs-paged-attn",
        "--test",
        "metal_cache_roundtrip",
        "--test",
        "metal_prefill",
    ]
    + SERIAL,
}


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def platform_info():
    display = json.loads(output("system_profiler", "SPDisplaysDataType", "-json"))
    gpu = display["SPDisplaysDataType"][0]
    return {
        "chip": gpu.get("sppci_model") or gpu["_name"],
        "gpu_cores": gpu.get("sppci_cores"),
        "macOS": output("sw_vers", "-productVersion")
        + " "
        + output("sw_vers", "-buildVersion"),
        "Xcode": output("xcodebuild", "-version").replace("\n", " "),
        "Metal": output("xcrun", "metal", "--version").splitlines()[0],
        "rustc": output("rustc", "-V"),
        "cargo": output("cargo", "-V"),
    }


def snapshot(dest):
    with subprocess.Popen(
        ["git", "archive", FIXED], cwd=ROOT, stdout=subprocess.PIPE
    ) as git:
        subprocess.run(["tar", "-xf", "-", "-C", dest], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("git archive failed")
    afq = (ROOT / AFQ).read_bytes()
    if hashlib.sha256(afq).hexdigest() != AFQ_SHA256:
        raise RuntimeError("AFQ source does not match the pinned Metal tests")
    (dest / AFQ).write_bytes(afq)
    originals = {}
    for name in RUNTIME:
        path = dest / name
        originals[path] = path.read_bytes()
        old = subprocess.check_output(["git", "show", BEFORE + ":" + name], cwd=ROOT)
        if name.endswith("sinks.rs"):
            marker = b"#[cfg(test)]\nmod tests {"
            if old.count(marker) != 1 or originals[path].count(marker) != 1:
                raise RuntimeError("Unexpected sink test module layout")
            old = old.split(marker)[0] + marker + originals[path].split(marker)[1]
        path.write_bytes(old)
    return originals


def run(stage, src, folder, env):
    cmd = COMMANDS[stage]
    log = folder / (stage + ".log")
    print(f"\n[{stage}] {' '.join(cmd)}\nLog: {log}", flush=True)
    with log.open("w") as stream:
        proc = subprocess.run(
            cmd, check=False, cwd=src, stdout=stream, stderr=subprocess.STDOUT, env=env
        )
    note = (
        " (expected for the original bugs, signatures checked in the report)"
        if stage == "before" and proc.returncode == 101
        else ""
    )
    print(f"[{stage}] cargo exited {proc.returncode}{note}", flush=True)
    return proc.returncode


def execute(folder):
    env = dict(
        os.environ,
        MISTRALRS_METAL_PLATFORMS="macos",
        MISTRALRS_METAL_PRECOMPILE="1",
        CARGO_TERM_COLOR="never",
        CARGO_PROFILE_TEST_DEBUG="0",
    )
    env["CARGO_TARGET_DIR"] = str(
        Path(env.get("CARGO_TARGET_DIR", folder.parent / "target")).resolve()
    )
    results = {}
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="source-") as tmp:
        src = Path(tmp)
        originals = snapshot(src)
        results["before"] = run("before", src, folder, env)
        for path, data in originals.items():
            path.write_bytes(data)
        for stage in ("fixed", "paged"):
            results[stage] = run(stage, src, folder, env)
    return results


# Require the specific failure inside its own Rust test, not just a failing cargo command.
SIGNATURES = {
    BATCH: r"keys=(?:5|1024), expected=-0\.(?:5|25), value=\S+",
    WIDTH: r"Error while loading function: sdpa_vector_with_sinks_float_4\b",
    FLINT: r"order \[[^\]]+\], row [12], token [456], vocab \d+, error \S+",
}
TEST = re.compile(r"^test (\S+) \.\.\. (ok|FAILED|ignored)\b", re.MULTILINE)
SUMMARY = re.compile(
    r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
    re.MULTILINE,
)


def parse(log):
    rows = TEST.findall(log)
    summaries = SUMMARY.findall(log)
    counts = collections.Counter(status for _, status in rows)
    totals = [sum(int(row[i]) for row in summaries) for i in (1, 2, 3)]
    if (
        len(dict(rows)) != len(rows)
        or not summaries
        or totals != [counts[s] for s in ("ok", "FAILED", "ignored")]
    ):
        raise ValueError("Incomplete, duplicate or inconsistent Rust test results")
    return dict(rows)


def evidence(log, name):
    section = log.partition(f"---- {name} stdout ----")[2].split("\n---- ")[0]
    match = re.search(SIGNATURES[name], section)
    return match.group() if match else None


def evaluate(folder, reference):
    run_info = json.loads((folder / "run.json").read_text())
    if any(
        info["before"] != BEFORE or info["fixed"] != FIXED
        for info in (run_info, reference)
    ):
        raise ValueError("The source revisions do not match this validation script")
    problems = []
    tests = {}
    probes = {}
    for stage in COMMANDS:
        log = (folder / (stage + ".log")).read_text(errors="replace")
        code = run_info["exits"][stage]
        try:
            rows = parse(log)
        except ValueError as exc:
            problems.append(f"{stage}.log: {exc} (cargo exit {code})")
            rows = {}
        if stage == "before":
            if code != 101 or rows.keys() != SIGNATURES.keys():
                problems.append("Expected a failing pre-fix run with all three probes")
            for name in SIGNATURES:
                result = rows.get(name, "missing")
                signal = evidence(log, name) if result == "FAILED" else None
                probes[name] = signal or (
                    "passed unexpectedly"
                    if result == "ok"
                    else f"{result} without expected signature"
                )
                if not signal:
                    problems.append(f"Unconfirmed pre-fix failure: {name}")
        else:
            if code or any(status != "ok" for status in rows.values()):
                problems.append(f"Inspect {stage}.log (cargo exit {code})")
            if rows.keys() & tests.keys():
                problems.append(f"Duplicate tests in {stage}.log")
            tests.update(rows)
    expected = set(reference["passed"])
    if len(expected) != 163 or not SIGNATURES.keys() <= expected:
        raise ValueError("Invalid M1 Max reference manifest")
    differences = {
        name: tests.get(name, "missing")
        for name in sorted(expected | tests.keys())
        if name not in expected or tests.get(name) != "ok"
    }
    if differences:
        problems.append("Fixed test results differ from M1 Max")
    return dict(
        run_info, probes=probes, tests=tests, differences=differences, problems=problems
    )


def report(folder):
    reference = json.loads((HERE / "m1-max.json").read_text())
    result = evaluate(folder, reference)
    chip = result["platform"]["chip"]
    passed = sum(status == "ok" for status in result["tests"].values())
    lines = [
        "# Metal validation",
        "",
        "PASS" if not result["problems"] else "REVIEW REQUIRED",
        "",
        f"Pre-fix runtime `{BEFORE}`  ",
        f"Fixed integration `{FIXED}`",
    ]
    if "afq_source_sha256" in result:
        lines.append(f"AFQ source SHA-256 `{result['afq_source_sha256']}`")
    lines += [
        "",
        "| Environment | M1 Max reference | This run |",
        "|---|---|---|",
    ]
    for key, value in result["platform"].items():
        lines.append(f"| {key} | {reference['platform'][key]} | {value} |")
    lines += [
        "",
        "## Before the fix",
        "",
        "| Probe | M1 Max | This run |",
        "|---|---|---|",
    ]
    for name, signal in result["probes"].items():
        lines.append(
            f"| {name.split('::')[-1]} | {reference['probes'][name]} | {signal} |"
        )
    lines += [
        "",
        "## After the fix",
        "",
        f"{chip} passed {passed} tests. M1 Max passed {len(reference['passed'])}.",
        "The comparison checks individual test outcomes, not speed or bitwise identity.",
        "",
    ]
    if not result["differences"] and not result["problems"]:
        lines.append(
            "All three pre-fix failure signatures reproduced. Every fixed test matched the M1 Max result."
        )
    lines += [f"- {problem}" for problem in result["problems"]]
    lines += [f"- {name} ({status})" for name, status in result["differences"].items()]
    (folder / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (folder / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), f"\nResults: {folder}")
    return int(bool(result["problems"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "target" / "metal-validation",
        help="parent directory for timestamped runs and the Cargo cache",
    )
    parser.add_argument(
        "--report", type=Path, help="rebuild a report from an existing run directory"
    )
    parser.add_argument("--expect-chip", help="require this GPU model, e.g. M2 Pro")
    args = parser.parse_args()
    if args.report:
        return report(args.report)
    info = platform_info()
    print(json.dumps(info, indent=2))
    if args.expect_chip and args.expect_chip.casefold() not in info["chip"].casefold():
        parser.error(f"Expected {args.expect_chip}, found {info['chip']}")
    for rev in (BEFORE, FIXED):
        if subprocess.call(["git", "cat-file", "-e", rev + "^{commit}"], cwd=ROOT):
            parser.error(
                "Both pinned commits are needed. Use a full clone of the validation branch."
            )
    folder = args.output.resolve() / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print(f"Saving validation to {folder}", flush=True)
    metadata = {
        "platform": info,
        "fixed": FIXED,
        "before": BEFORE,
        "afq_source_sha256": AFQ_SHA256,
        "exits": execute(folder),
    }
    (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return report(folder)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        sys.exit(f"Validation could not finish: {error}")
