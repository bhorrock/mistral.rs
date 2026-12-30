# Metal decode validation on a second Mac

Use an Apple Silicon Mac with Python 3.9 or later, Git, Rust 1.95 or later, Xcode, and a working `xcrun metal --version`. Cargo may need network access to fetch locked dependencies. The tests use synthetic inputs and embedded reference tensors. No Hugging Face credentials, model downloads, or Python packages are needed.

From a new directory on the M2 Pro, run

```sh
git clone --single-branch --branch validation/metal-cross-device https://github.com/bhorrock/mistral.rs.git mistral-metal-check
cd mistral-metal-check
python3 scripts/metal_validation/run.py --expect-chip "M2 Pro"
```

If the branch is already checked out, only the Python command is needed. Avoid a shallow clone because the comparison needs two commits. The chip check is optional for other Macs.

The runner prints each log path as it starts. The first build and runtime shader compilation can each take several minutes. To use an external disk, add `--output "/Volumes/UGREEN 2TB/Codex/metal-m2-pro"`. An existing `CARGO_TARGET_DIR` overrides the build cache location.

## What the runner checks

1. Export [the fixed integration tree](https://github.com/bhorrock/mistral.rs/commit/b9bae8490f1e2c7f965482afb2d44a8dce39fc7f) into a temporary directory. Copy the hash-checked AFQ source from this checkout so both runs use the chunked reference tests. The runner records its SHA-256 in `run.json`. Substitute [the pre-fix runtime](https://github.com/bhorrock/mistral.rs/commit/a6a69b017e22c09d8144e03e7f8f31326a058ea2) in four files, keeping the exact same test code. Both sides include the prerequisite Metal shader compilation fixes. The working tree and Git index stay untouched.
2. Confirm the batch bug with distinct per-head sinks and opposite row values, and independently with Flint's order and duplicate-row test. Confirm the unsupported-width bug with the missing four-wide shader. A failed compile, a device error, or a different assertion cannot satisfy these checks. Exact erroneous values can vary by GPU.
3. Restore the fixed files. Run core and quantization tests with the Metal feature, including opt-in hardware tests, then the two paged-attention targets. Check all 163 test names against the M1 Max manifest. The fixed tests cover both short and 1,024-key decode and widths 4, 80, 112 and 192. The pre-fix tests stop at their first failing assertion in each case.
4. Write a Markdown comparison, machine-readable JSON and logs under a timestamped directory. The default parent is `target/metal-validation`. The comparison covers correctness and toolchain versions. Test times are not throughput benchmarks.

## Reading the result

A zero exit means the three original failure signatures were confirmed and every expected fixed test passed. A nonzero exit requires review. An unexpected pre-fix pass is recorded separately from a fixed regression. In particular, the original out-of-bounds sink read can behave differently across devices.

Keep `comparison.md` and `results.json` for comparison. The raw logs may contain local filesystem paths. To regenerate the report without compiling, use `python3 scripts/metal_validation/run.py --report PATH_TO_RUN_DIRECTORY`.

Run `python3 scripts/metal_validation/test_run.py` to exercise report parsing without Metal.
