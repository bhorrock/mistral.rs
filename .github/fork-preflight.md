# Fork preflight

Run [Fork preflight](https://github.com/bhorrock/mistral.rs/actions/workflows/fork-preflight.yml)
from the fork's master branch. Set the target to a trusted branch on the fork
or a full commit SHA. Use the same SHA for each profile when comparing results.
The run summary links to the tested commit. GitHub attaches the run to the
workflow branch, so share the run URL with the PR.

| Profile | Coverage |
| --- | --- |
| quick | Linux default crates, formatting, installer, documentation links and spelling |
| linux | Everything in quick plus core, quantization and vision tests, workspace Clippy and workspace Rust docs without dependencies |
| windows | Default crates, the same Rust tests and both PowerShell installers |
| macos | Default crates, Metal workspace check, the same CPU tests and installer |

Use quick while iterating or go straight to linux before opening a PR.
Add windows for portability or installer changes and macos for Apple changes.
Each dispatch uses one runner. A queued Mac cannot hold up a Linux result.
Repeating a profile for the same target cancels a superseded run.

After pushing your feature branch to the fork, run from its checkout:

```sh
gh workflow run fork-preflight.yml -R bhorrock/mistral.rs --ref master \
  -f target="$(git rev-parse HEAD)" -f profile=linux
gh run list -R bhorrock/mistral.rs --workflow fork-preflight.yml --limit 5
```

The workflow uses read-only repository permissions and passes no model tokens.
It checks Metal compilation only. Run hardware tests separately on a Mac or CUDA host.
Spelling allows two existing CUDA tile identifiers that upstream CI may still flag.

Keep fork workflow changes out of upstream PRs by branching from upstream master.
A forced sync of fork master can remove the workflow.

## Local Metal tests

Use a regular macOS Terminal with Python 3.10 or later, Cargo, Xcode and the Metal toolchain.
The runner checks for a GPU and a command queue before building. Use a full fork clone
with the test/position-controlled-retrieval branch fetched. The two suites run different
pinned sources, independent of your checked-out branch and local changes.

```sh
python3 scripts/run_metal.py
python3 scripts/run_metal.py --mode both
python3 scripts/run_metal.py --suite conformance
```

- The default runs the two Metal sink decode regressions from [PR #2634](https://github.com/EricLBuehler/mistral.rs/pull/2634) at `46d242db`. The pinned tree is also available through the original fork commit `a2b1a1a2`.
- The conformance suite runs the 176 tests in the [M1 Max manifest](https://github.com/bhorrock/mistral.rs/blob/4d4fd061/scripts/metal_validation/m1-max.json) against its fixed integration commit, `e1e87b0d`. This includes CPU, Metal and paged attention tests. It omits the deliberate pre-fix failures.
- The default uses macOS precompiled shaders. Choose `--mode runtime` for runtime compilation or `--mode both` to test both paths sequentially.
- Use `--repo /path/to/clone` when launching outside the clone. Use `--output "/Volumes/External/Metal tests"` to keep temporary source exports, Cargo targets, the Swift module cache and per-run logs on an external disk. The default is `target/metal-local` in the clone. Cargo may download locked dependencies on first use.

Each run prints its results directory and writes `results.json` plus one log per attempted build mode.
A passing run requires successful Cargo exits and every expected test name exactly once per mode.
No model download, token, GitHub runner registration or automatic job trigger is required.
