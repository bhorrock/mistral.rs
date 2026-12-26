# mistralrs-agent-eval

Staged checks for a local GGUF agent model, run through the public `mistralrs` agent API. All tools are mocks.

```bash
cargo run --release -p mistralrs-agent-eval --features metal -- \
  --model-dir DIR --file MiniCPM5-1B-F16.gguf --revision "$(git rev-parse HEAD)" --output report.json tools --config c
```

| Command | Stage |
|---|---|
| `inference` | Generation, multi-turn history and context growth |
| `logits` | Token ids and logits for `scripts/compare_logits.py REPORT REFERENCE_MODEL_DIR` |
| `smoke` | One complete agent cycle per tool |
| `tools --config a\|b\|c` | The 120-case suite |

Configuration A must be built from the milestone 1 commit with this package as of ae21463; B and C differ only in strict mode. The process exits non-zero when a gate fails. `semantically_correct` requires exactly the expected successful calls. `completed` also requires a finished answer containing the returned values. Calls that hit a simulated fault count as retries, not as extra calls.

On a GPU, set `--kv-tokens` so the KV cache does not reserve most of the memory. `--max-tokens-per-step` stops a reply that repeats itself; such cases are reported as `truncated` and never count as completed.

The scorer validates arguments itself, so an invalid call that the library lets through is counted. In configurations A and B, the library turns unrecognised booleans into `false` before the callback runs, so those appear as wrong values and not as invalid calls.
