# Metal decode validation on a second Mac

Use an Apple Silicon Mac with Python 3.9 or later, Git, Rust 1.95 or later, Xcode, and a working `xcrun metal --version`. Cargo may need network access to fetch locked dependencies. The tests use synthetic inputs and embedded reference tensors. No Hugging Face credentials, model downloads, or Python packages are needed.

From a full checkout of `integration/decision-conformance` on the M2 Pro, run

```sh
python3 scripts/metal_validation/run.py --expect-chip "M2 Pro"
```

Avoid a shallow clone because the comparison needs two commits. The chip check is optional for other Macs.

The runner prints each log path as it starts. The first build and runtime shader compilation can each take several minutes. To use an external disk, add `--output "/Volumes/UGREEN 2TB/Codex/metal-m2-pro"`. An existing `CARGO_TARGET_DIR` overrides the build cache location.

## What the runner checks

1. Export the fixed integration tree (`e1e87b0d`) into a temporary directory. Substitute [the pre-fix runtime](https://github.com/bhorrock/mistral.rs/commit/a6a69b017e22c09d8144e03e7f8f31326a058ea2) in four files, keeping the exact same test code. Both sides include the prerequisite Metal shader compilation fixes. The working tree and Git index stay untouched.
2. Confirm the batch bug with distinct per-head sinks and opposite row values, and independently with Flint's order and duplicate-row test. Confirm the unsupported-width bug with the missing four-wide shader. A failed compile, a device error, or a different assertion cannot satisfy these checks. Exact erroneous values can vary by GPU.
3. Restore the fixed files. Run core and quantization tests with the Metal feature, including opt-in hardware tests, then the two paged-attention targets. Check all 176 test names against the M1 Max manifest. The fixed tests cover both short and 1,024-key decode and widths 4, 80, 112 and 192. The pre-fix tests stop at their first failing assertion in each case.
4. Write a Markdown comparison, machine-readable JSON and logs under a timestamped directory. The default parent is `target/metal-validation`. The comparison covers correctness and toolchain versions. Test times are not throughput benchmarks.

## Decision coverage

The manifest adds 13 tests for Nemotron 3.5 Decision 8B and LiquidAI LFM3 d1. To run just these tests from the working tree, use

```sh
cargo test --locked --features metal -p mistralrs-core --lib -- --test-threads=1 nemotron_decision::packed::backend_equivalence nemotron_decision::packed::external_conformance nemotron_decision::scoring::decision_conformance lfm3_d1::decision_conformance
```

Omit `--features metal` for CPU coverage.

* External conformance checks typed predicate, choice and score answers against known probabilities and each model's confidence rule. Nemotron also checks packed logits against the embedded Transformers fixture.
* Backend equivalence compares both attention implementations with a dense FP32 reference. Unequal question lengths exercise shared state, question isolation and chunk boundaries.
* Batch invariance compares single questions with reordered batches, duplicate questions and changed neighbors. Nemotron checks packed logits. In d1 the shared state can read questions, so changing one can affect other logits. Its test holds logits fixed and checks question planning, slot assignment and answer decoding.

## Reading the result

A zero exit means the three original failure signatures were confirmed and every expected fixed test passed. A nonzero exit requires review. An unexpected pre-fix pass is recorded separately from a fixed regression. In particular, the original out-of-bounds sink read can behave differently across devices.

Keep `comparison.md` and `results.json` for comparison. The raw logs may contain local filesystem paths. To regenerate the report without compiling, use `python3 scripts/metal_validation/run.py --report PATH_TO_RUN_DIRECTORY`.

Run `python3 scripts/metal_validation/test_run.py` to exercise report parsing without Metal.

For full checkpoints, precision sweeps and CUDA comparisons, see the [SystemOne evaluation guide](../evaluation/README.md). The pinned Metal manifest stays independent of model downloads.
