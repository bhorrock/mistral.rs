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
| `tools --config a\|b\|c` | The 120-case suite, or 40 unseen cases with `--suite held-out` |
| `context --lengths 1000,2000,...` | Stage 4: recall, tool choice, caching, isolation, overflow and restart in long conversations |

Configuration A must be built from the milestone 1 commit with this package as of ae21463; B and C differ only in strict mode. The process exits non-zero when a gate fails. `semantically_correct` requires exactly the expected successful calls. `completed` also requires a finished answer containing the returned values. Calls that hit a simulated fault count as retries, not as extra calls.

To test a model on another machine, replace `--model-dir` and `--file` with `--server http://HOST:8000/v1` for any OpenAI-compatible API. The cases, tools, checks before execution and scoring are the same, but decoding is up to the server, so this does not test this library's grammars. By default the server is not told that tools are strict, because some servers then replace an out-of-range value with an allowed one; `--server-strict` passes the flag on. The report names the served model. `smoke` and `tools` work this way; an API key is read from the variable named by `--api-key-env`.

`--delegate-server URL` adds a stronger model that can take over a request. `--delegate-policy unsure|eager` lets the model under test choose, through a `delegate` tool; `--check risky|all` has the stronger model approve calls before they run, and hands over when it refuses one; `--escalate` hands over when a call was rejected or failed or a reply was cut off. The stronger model gets the user's words, any note and the calls already made, then finishes the job alone. Scores describe the pair, and `handoff` in each case holds the reason and the first model's attempt.

`context` puts each request after a generated conversation of the given prompt length. Recall asks for a fact or an earlier tool result planted at six depths; tool choice repeats every fourth planned case. `effective_context` is the longest length up to which recall stays at 90% and tool choice within 10 points of its score without a conversation. It is reported, not gated: the command passes when the session checks pass and no request fails or runs an invalid call. Set `--max-model-len` and `--kv-tokens` at least 2,048 tokens above the longest length. With `--check` or `--escalate`, the stronger model also receives the conversation.

On a GPU, set `--kv-tokens` so the KV cache does not reserve most of the memory. `--max-tokens-per-step` stops a reply that repeats itself; such cases are reported as `truncated` and never count as completed.

`--thinking` lets the model reason first. `--ask-user` adds a tool for asking the user, which is free only in the `invalid` category and counts as an extra call elsewhere. `--auto-retry` repeats failed reads, LED changes and stored values, but never movement; a pass then shows what the agent recovered from, not the model. `--distance-check` refuses movement unless the user's own words give a distance; refused calls never run, and a pass then shows what the program prevented. Tune on the planned cases and use the held-out ones only to confirm.

The scorer validates arguments itself, so an invalid call that the library lets through is counted. In configurations A and B, the library turns unrecognised booleans into `false` before the callback runs, so those appear as wrong values and not as invalid calls.
