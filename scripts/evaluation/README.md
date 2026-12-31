# SystemOne evaluation

Run from the repository root with Python 3.11 or newer. The harness uses only the standard library. Use a full Git checkout, the model assets, and a release build for performance measurements. Keep results outside the source tree or in target/. Each invocation requires a new output directory.

## Start on Metal

On Apple Silicon install Xcode and the Metal toolchain. Build the CLI and run the shared CPU and GPU tests first.

```sh
cargo build --locked --release -p mistralrs-cli --features metal
cargo test --locked -p mistralrs-core --features metal --lib -- --test-threads=1 nemotron_decision lfm3_d1::decision_conformance
python3 -m unittest discover -s scripts/evaluation -t .
python3 scripts/metal_validation/test_run.py
```

Use local snapshots with the tokenizer, configuration, calibration and templates from the same revision. These example paths are relative to the repository. The revision is a declaration for comparison, not a download selector. Confirm your snapshot before running.

```sh
python3 -m scripts.evaluation run --backend metal --family nemotron \
  --binary target/release/mistralrs --weights ../nemotron-bf16 \
  --revision cb83b363e8cbef0b2345a5f656eee0c5fc820146 \
  --isq none q8_0 --sizes 1 3 --context 512 4096 --limit 4096 \
  --questions 1 3 --workers 1 2 --repeat 3 --output target/nem-metal

python3 -m scripts.evaluation run --backend metal --family d1 \
  --binary target/release/mistralrs --weights ../decision-d1 \
  --revision 8d1a2371d74692795ed438fef5c425f2978c80f0 \
  --isq none q8_0 --sizes 1 3 --context 512 --questions 1 3 \
  --workers 1 2 --repeat 3 --output target/d1-metal
```

The first command uses NVIDIA Nemotron 3.5 Decision 8B BF16. The second uses LiquidAI/d1-2B. Both convert to FP16 by default. Use named ISQ formats supported on the chosen backend. For example, extend a sweep with `q6k q5k q4k`. AFQ is backend-specific. This workflow does not load the native mixed NVFP4 checkpoint.

Each managed run launches a separate loopback server on a free port, waits for model discovery, and stops only the child it started. Each precision reloads the original weights. The first unquantized run provides the reference unless you pass `--reference PATH_TO_RESULTS_JSON`. Check load logs for the actual layer assignments. ISQ names record requested settings and cannot establish which layers were quantized.

For a running server replace `--binary ... --weights ...` with `--url http://127.0.0.1:1234`. Give one precision, the actual dtype, context cap and revision. Use `--model ID` for a named model and `--pid PID` for local process sampling. Run on the server host for meaningful telemetry. The client checks the server's device inventory and build flags. This does not prove every operation ran on that device.

## Repeat on DGX Spark

Use a CUDA-enabled aarch64 Rust build environment with a working CUDA toolkit and nvidia-smi. Run these commands on the Spark.

```sh
cargo build --locked --release -p mistralrs-cli --features cuda
cargo test --locked -p mistralrs-core --features cuda --lib -- --test-threads=1 nemotron_decision lfm3_d1::decision_conformance
```

Repeat either invocation above with `--backend cuda`, the corresponding local weights path and a new output directory. Keep the revision, dataset, seed, precision, sizes and workload identical. Copy the reference results.json to the comparison machine. For example, compare FP16 runs with illustrative thresholds.

```sh
python3 -m scripts.evaluation compare --reference target/nem-metal/none/results.json \
  target/nem-cuda/none/results.json --max-error 0.015 --min-agreement 0.99
```

The comparison checks case IDs, ordered request hashes, labels, rendered token counts, context trials and serving matrix. It allows different devices, dtypes and ISQ formats. Change one at a time to attribute drift. Absolute probability error and agreement are reported separately for each set size. Default thresholds are descriptive (maximum error 1 and minimum agreement 0). Tighten them for regression gates. A failed check, incomplete run, retrieval error or threshold violation causes a nonzero exit. A failing server can leave partial observations. Review them and use a fresh directory for a rerun.

## Workloads

* The default smoke corpus shares text and JSON routing questions across models. Nemotron also checks the existing FP32 refund reference at the pinned revision, plus packed isolation. d1 checks peak confidence. The d1 shared state can see questions, so changing one can legitimately change other predictions.
* Use `--limit-cases 2` for a quick check. Use `--regression` for 54 deterministic combinations of routing, timing and cancellation. These synthetic labels test behavior. They cannot establish real deployment accuracy.
* Use `--corpus labelled.jsonl` for held-out data. Each line has a unique id, state, ordered questions and a label for every answer. Use booleans for noul, option keys for single choice and zero-based integer levels for score. The common suite covers text and JSON state. Media and extraction are outside its scope.
* For long reads, increase `--limit` progressively. An example for Nemotron is `--limit 131072 --context 4096 8192 16384 32768 65536 131072`. Run one size at a time if memory is tight. Larger reads can take much longer than the default 1200 second timeout. Set `--timeout` accordingly. d1 uses its own checkpoint limit.
* Each context case places a fact and a distractor at the beginning, middle or end. A single question avoids counting repeated state across independent reads. Calibration uses the server's rendered input token count, including template overhead. The timed row contains only the matching request. At the configured limit a one-token overflow must produce a specific HTTP 400 length error. An unrelated error fails the run.
* `--questions 1 4 16 64 --workers 1 2 4 --repeat 5` benchmarks independent and shared reads on the first case. The runner cycles its questions with distinct IDs. Each cell warms up once and sends workers times repeat requests. It checks probability drift against the warmup. Repeats also apply to retrieval. Throughput uses elapsed wall time and reported input tokens. Latency includes HTTP and queueing.

Example JSONL line

```json
{"id":"case-1","state":{"message":"Return my payment."},"questions":{"refund":{"type":"noul","instructions":"Refund requested?"},"route":{"type":"choice","instructions":"Choose a team.","criteria":{"billing":null,"support":null}},"priority":{"type":"score","instructions":"Rate urgency.","criteria":["low","high"]}},"labels":{"refund":true,"route":"billing","priority":0}}
```

## Interpreting results

settings.json captures sweep arguments and the checkout revision. Each precision writes observations.jsonl, results.json and report.md. Managed servers also write server.log. Treat these files as sensitive if using private data. The JSON includes per-layout accuracy, counts, Wilson 95% intervals for binary correctness, Brier scores and ordinal mean absolute error. Intervals assume independent observations and are descriptive on related synthetic cases. Choice Brier sums squared errors over options. A noul probability of 0.5 counts as true.

Quality deltas are candidate minus reference. Serving ratios are candidate divided by reference. Memory is sampled during evaluation, excluding model load. RSS is process resident memory, not Metal allocation size. CUDA process memory is included when nvidia-smi exposes it. Unified memory and short peaks may not be visible in these measurements. Use a device profiler for peak allocation claims.

## Locate a Nemotron retrieval boundary

Run the Python probe from the repository root. It uses the existing FP16 server binary, the local Nemotron BF16 snapshot and a fixed 32,768-token server limit. No Rust rebuild is required for the Python changes. Check that the snapshot matches revision `cb83b363e8cbef0b2345a5f656eee0c5fc820146`.

```bash
python3 -m scripts.evaluation.boundary \
  --original ../decision-nem-context-32k/none/results.json \
  --output ../decision-boundary-middle
```

The default CUDA run uses the original 32K middle case's random stream, red Orion, blue Vega and the same option order. At shorter lengths it truncates the random filler prefix, retains the eight-word calibration suffix and positions the evidence halfway through the filler. At 16,384 and 16,385 tokens, the two inputs differ by one filler word after the evidence. A short request estimates template overhead. Every measured request must match the server's rendered token count. Use `--position begin` or `--position end` to move only the fact and distractor. The separate `--pair` option selects which original position supplies the color pair. Use a different output directory per control or seed.

With `--original` the runner imports one 32K observation after checking its ordered request hash, token count, labels, checkpoint metadata, backend and server build. A completed run with an incorrect prediction is valid evidence. Omit this flag to measure 32K again, including when changing the seed or position. For Metal use `--backend metal`. To use an existing FP16 server with no ISQ, supply `--url http://127.0.0.1:1234`.

The probes sample lengths 16,384, 16,385, 24,576 and 32,768. The default boundary is a crossing of the correct option's probability below 0.5. This diagnostic threshold is distinct from top-one correctness and the model's adjusted confidence. The search bisects each observed drop or recovery to an interval no wider than 1,024 tokens. A crossing describes the tested prompt. There may be undetected reversals between samples. An empty list means no sampled crossing. Use `--targets 16383 16384 16385 20480 24576 28672 32768` for a broader initial scan, `--resolution 0` for explicit probes only, or `--resolution 1` to refine sampled transitions to adjacent lengths.

Rerun with the same output directory and a smaller resolution to refine without repeating completed probes. Each completed request is flushed to observations.jsonl. Keep settings.json and server.json with this file. In boundary.json, `intervals` records probability threshold crossings and `choice_intervals` records changes in correctness. Only the former drive bisection. To narrow a correctness interval independently, add its midpoint to `--targets` with `--resolution 0`. Four-way entropy near two bits and a small winning margin indicate weak discrimination even for a correct prediction. Compare multiple seeds and evidence placements before attributing a change to a model component.

## Nemotron 3.5 Decision 8B on Metal and CUDA, 2026-12-30

The first sampled transition was between 25,216 tokens (red, P(red) = 0.993479) and 25,344 (green, P(red) = 0.194514). Both the 0.5 threshold and correctness changed across this interval. Green still won at 25,600. Red recovered at 26,624 with only 0.420045 probability, then lost at 28,672 and 32,768. Treat this as a local bracket on one prompt, not a reliable maximum context length.

The [Metal measurements](nemotron-metal-middle.csv) include the ordered request hash, all four probabilities, top-two margin, adjusted confidence, entropy and elapsed seconds. One request per length, no ISQ. These times are from a development build.

* Apple M1 Max, 64 GiB, Metal server `283a3af41c68b5defc354cc7aa0d1c9e7f922681`, FP16 weights converted from the pinned BF16 snapshot above. Server limit 32,768 throughout.
* Middle placement, seed 20260904, anchor 32,768. Orion is red and Vega is blue. The template adds 164 tokens. Changing length also changes the amount of filler and the absolute location of the evidence.
* At 16,384 and 16,385 tokens, P(red) was 0.991484 and 0.990539. There was no immediate collapse when the first position entered the next attention temperature band. The shared Mistral query scaling code predates the decision port (`1fdb4515`). This experiment does not isolate floating-point conversion order.
* At 32,768 tokens both Metal and the original DGX Spark CUDA run (`7b0ba65e`) chose green. In red, blue, green, yellow order the reported CUDA probabilities were 0.206920, 0.257516, 0.269874 and 0.265690. The maximum absolute difference from Metal was below 0.0009.

The [DGX Spark CUDA results](nemotron-cuda-middle.csv) reproduce Metal's correctness at all ten lengths. P(red) dropped from 0.993551 to 0.194088 across the same 128-token interval. Both backends briefly selected red again at 26,624 despite P(red) staying below 0.5. The largest absolute difference in P(red) was 7.36 percentage points at 25,088, where both still chose red. Agreement on correctness alone would miss this difference.

The CUDA CSV preserves the rounded console values from the GB10 FP16 run with no ISQ. Nine requests were measured on the release binary and the 32,768-token observation was imported from the earlier run. The console did not report the selected colors for the misses. To investigate the shared drop, replay 25,216 and 25,344 on an independent engine with the same weights, precision, rendered tokens and attention layout. Treat NVFP4 as a separate quantization comparison.

To compare the same lengths on Spark, use the original CUDA run for the endpoint at 32,768 and disable adaptive sampling.

```bash
python3 -m scripts.evaluation.boundary \
  --original ../decision-nem-context-32k/none/results.json \
  --targets 16384 16385 24576 25088 25216 25344 25600 26624 28672 32768 \
  --resolution 0 --output ../decision-boundary-middle
```

### Independent replay on DGX Spark with vLLM NVFP4

The [seven NVFP4 requests](nemotron-vllm-nvfp4-middle.csv) used the existing
`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` service on the GB10. The
dedicated image reported vLLM `0.35.0rc1.dev724+g910d7541d`. The loaded
checkpoint revision was unverified. The CSV preserves console precision and
request order.

The replay regenerated each case from the CUDA observation's word count and
settings, checked its harness fingerprint, then sent the state and questions
to `/v1/systemone` with the vLLM model ID. It omitted the harness's
`set_size` field. All seven reported input counts matched the targets.
vLLM reported one output token per request. Matching counts alone cannot
establish identical token IDs or attention layouts.

vLLM selected red on 7/7 requests and mistral.rs FP16 on 5/7. At 25,344
tokens P(red) was 0.991756 versus 0.194088. At 25,600 it was 0.992746
versus 0.198672. The median of the seven paired latency ratios (mistral.rs
seconds divided by vLLM seconds) was 18.71. Each length was timed once
with different engines, weights and precision. These measurements cannot
isolate the effect of any one variable. No NVFP4 observations were collected
at 28,672 or 32,768 in this run.

### Independent replay on DGX Spark with vLLM BF16

The [BF16 replay](nemotron-vllm-bf16-middle.csv) used the same middle
placement and request reconstruction as the NVFP4 run. The server reported
`nemotron-decision-bf16` and a 32,769-token limit. All ten input counts
matched, including 32,768. The recipe requested the pinned BF16 revision
above. The console output alone does not verify the loaded revision or dtype.

vLLM BF16 and both mistral.rs FP16 runs got the same six cases right and
the same four wrong. From 25,216 to 25,344 tokens, vLLM P(red) fell from
0.994195 to 0.194005. At 25,344 that was within 0.000083 of the reported
CUDA FP16 value, but vLLM chose blue and Metal chose green. All three
briefly recovered at 26,624. Here vLLM P(red) was 0.340416, the largest
absolute difference from CUDA FP16 (6.49 percentage points).

On the seven lengths shared with NVFP4, vLLM BF16 scored 5/7 and vLLM
NVFP4 scored 7/7. The failure pattern extends beyond mistral.rs. These
runs do not isolate the effect of quantization, checkpoint differences
or prompt content. Verify loaded revisions and replay the transition
with other filler seeds while holding the color pair fixed before
generalizing the result.

The median of the ten paired latency ratios (mistral.rs CUDA FP16 seconds
divided by vLLM BF16 seconds) was 15.99. At 32,768 the respective times
were 226.7 and 12.45 seconds. This comparison uses one timed observation
per length and different execution precisions.

### FP16 comparison on DGX Spark

The [vLLM FP16 replay](nemotron-vllm-fp16-middle.csv) reported model ID
`nemotron-decision-fp16` and a 32,769-token limit. The probe checked each
request fingerprint and input token count before printing a result.
The recipe requested the same checkpoint revision as mistral.rs CUDA and
FP16 execution. The server alias alone cannot verify the loaded revision
or dtype. The CSV preserves console order and the reported P(red) delta
(vLLM minus mistral.rs CUDA), calculated before rounding the probabilities.

Both FP16 engines on CUDA got the same six cases right and the same four
wrong, including the drop from 25,216 to 25,344 and recovery at 26,624.
The saved Metal choices also match all ten vLLM FP16 choices. The CUDA
summary only supports comparison of correctness and P(red) across all
lengths. Eight absolute differences were below 0.04 percentage points.
At 25,088 and 26,624 vLLM assigned red 7.558 and 3.866 percentage points
less, respectively. Keep these cases when checking probability drift.

| Rendered tokens | mistral.rs CUDA FP16 (s) | vLLM FP16 (s) | Latency ratio |
| ---: | ---: | ---: | ---: |
| 16,384 | 56.7 | 4.67 | 12.14x |
| 25,344 | 134.7 | 8.42 | 16.00x |
| 32,768 | 226.7 | 12.58 | 18.02x |

The median paired latency ratio across all ten lengths was 15.82x. Each
length has one timing per engine, including the imported 32,768-token
CUDA observation. Repeat with warmups and profile the same requests
before attributing the gap to an individual kernel.
