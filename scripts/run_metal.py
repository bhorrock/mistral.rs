#!/usr/bin/env python3
"""Run pinned Metal regressions from a local Terminal with GPU access."""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PR_HEAD = "46d242db382e3c9956a7159e92eb2dd2af491564"
# The original fork commit and the two commits submitted for review have the same tree.
PR_TREE = "0d52e6e8fb4994c085019a4bd1e1c28492e6f907"
MANIFEST = "b0797d7c8fd7a12e5e00dfbba62a5233f790e6ee"
SINKS = [
    "attention::backends::sinks::tests::metal_sink_decode_reuses_per_head_logits_across_batch_rows",
    "attention::backends::sinks::tests::metal_sink_decode_handles_heads_without_vector_kernels",
]
CARGO = ["cargo", "test", "--locked", "--features", "metal"]
SERIAL = ["--", "--test-threads=1"]
PROBE = """
import Darwin
import Metal
guard let device = MTLCreateSystemDefaultDevice(),
      !MTLCopyAllDevices().isEmpty,
      device.makeCommandQueue() != nil else {
    print("No usable Metal device or command queue. Run from a local macOS Terminal.")
    exit(2)
}
print(device.name)
"""


def output(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def plan(repo, suite):
    if suite == "sinks":
        tree = PR_TREE
        expected = SINKS
        commands = [CARGO + ["-p", "mistralrs-core", "--lib"] + SERIAL + ["--exact", *SINKS]]
    else:
        manifest = json.loads(output("git", "cat-file", "blob", MANIFEST, cwd=repo))
        tree = output("git", "rev-parse", manifest["fixed"] + "^{tree}", cwd=repo)
        expected = manifest["passed"]
        commands = [
            CARGO
            + ["-p", "mistralrs-core", "-p", "mistralrs-quant", "--lib"]
            + SERIAL
            + ["--exact", "--include-ignored", *expected],
            CARGO
            + [
                "-p",
                "mistralrs-paged-attn",
                "--test",
                "metal_cache_roundtrip",
                "--test",
                "metal_prefill",
            ]
            + SERIAL,
        ]
    if subprocess.call(["git", "cat-file", "-e", tree + "^{tree}"], cwd=repo):
        raise RuntimeError(
            "Missing pinned tree. Fetch the fork's test/position-controlled-retrieval branch."
        )
    return tree, expected, commands


def snapshot(repo, tree, dest):
    with subprocess.Popen(["git", "archive", tree], cwd=repo, stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "-xf", "-", "-C", dest], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Could not export the pinned sources")


def run_tests(commands, src, env, log):
    passed = []
    with log.open("w") as stream:
        for cmd in commands:
            print(" ".join(cmd), file=stream, flush=True)
            with subprocess.Popen(
                cmd,
                cwd=src,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            ) as proc:
                for line in proc.stdout:
                    print(line, end="", file=stream, flush=True)
                    if line.lstrip().startswith(("Compiling ", "test ", "error", "running ")):
                        print(line.rstrip(), flush=True)
                    match = re.fullmatch(r"test (\S+) \.\.\. ok", line.strip())
                    if match:
                        passed.append(match[1])
                if proc.wait():
                    raise RuntimeError(f"Cargo exited {proc.returncode}. See {log}")
    return passed


def verify(expected, passed):
    if not expected or sorted(passed) != sorted(expected):
        missing = sorted(set(expected) - set(passed))
        raise RuntimeError(
            f"Expected {len(expected)} named passes, saw {len(passed)}. Missing: {missing}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Full fork checkout")
    parser.add_argument("--output", type=Path, help="Parent for run logs and Cargo target")
    parser.add_argument("--suite", choices=["sinks", "conformance"], default="sinks")
    parser.add_argument("--mode", choices=["precompiled", "runtime", "both"], default="precompiled")
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    root = (args.output or repo / "target" / "metal-local").resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(tempfile.mkdtemp(dir=root, prefix=f"{stamp}-{args.suite}-"))
    print(f"Results: {folder}", flush=True)
    result = {"suite": args.suite, "mode": args.mode, "runs": {}, "status": "incomplete"}
    try:
        probe = subprocess.run(
            ["xcrun", "swift", "-module-cache-path", str(root / "swift-cache"), "-e", PROBE],
            capture_output=True,
            check=False,
            text=True,
        )
        if probe.returncode or not probe.stdout.strip():
            raise RuntimeError(probe.stdout.strip() or probe.stderr.strip() or "Metal probe failed")
        result["gpu"] = probe.stdout.strip()
        print(f"GPU: {result['gpu']}", flush=True)
        result["macos"] = output("sw_vers", "-productVersion")
        result["rustc"] = output("rustc", "-V")
        result["metal"] = output("xcrun", "metal", "--version").splitlines()[0]
        tree, expected, commands = plan(repo, args.suite)
        result["tree"] = tree
        if args.suite == "sinks":
            result["pr_head"] = PR_HEAD
        print(f"Testing tree {tree} ({len(expected)} tests)", flush=True)
        modes = ["precompiled", "runtime"] if args.mode == "both" else [args.mode]
        with tempfile.TemporaryDirectory(dir=root, prefix="source-") as src:
            snapshot(repo, tree, src)
            for mode in modes:
                log = folder / f"{mode}.log"
                print(f"{mode}: {log}", flush=True)
                env = dict(
                    os.environ,
                    CARGO_TARGET_DIR=str(root / "target"),
                    MISTRALRS_METAL_PLATFORMS="macos",
                    CARGO_TERM_COLOR="never",
                    MISTRALRS_METAL_PRECOMPILE="1" if mode == "precompiled" else "0",
                    CARGO_PROFILE_TEST_DEBUG="0",
                )
                passed = run_tests(commands, src, env, log)
                verify(expected, passed)
                result["runs"][mode] = passed
                print(f"PASS {mode}: {len(passed)}/{len(expected)}", flush=True)
        result["status"] = "passed"
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        result.update(status="failed", error=str(exc))
        print(f"STOP: {exc}", file=sys.stderr)
        return 1
    finally:
        report = folder / "results.json"
        report.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
