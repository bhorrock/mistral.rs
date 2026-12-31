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
