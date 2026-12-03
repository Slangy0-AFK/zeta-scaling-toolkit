# 200K Blockwise Experiment — Master Report

**Experiment ID:** `c7cfe2d84e604d2bbd407578f860ce6d`  
**Run date:** 2026-12-03 UTC  
**Overall result:** **PARTIAL**

## Executive result

The run processed all 200,000 tokens with the pinned SmolLM2 revision. Comparable
prefill throughput was **156.37 tokens/sec**, or **16.52×** the 9.463-token/sec
baseline, so the 150-token/sec target was met on the same prefill-only
measurement method. The complete process took 1,525.18 seconds; including model
load and evaluation, end-to-end throughput was **131.13 tokens/sec**, below
150 tokens/sec.

The run is not an unqualified success: long-range exact retrieval failed at all
three tested positions (0/3), and MathMesh did not record per-segment admissions
for the local inference stream. The hard request limit was not changed, and
oversized requests were denied.

## Status summary

| Area | Status | Result |
|---|---|---|
| 200,000-token processing | **PASS** | Final position 199,999; 1,202 stream forward calls |
| 150 tokens/sec target | **PASS, qualified** | 156.37 tokens/sec on the comparable prefill-only metric; 16.52× baseline |
| End-to-end throughput | **PARTIAL** | 131.13 tokens/sec including complete process runtime |
| Long-range exact retrieval | **FAIL** | 0/3 at beginning, middle, and end |
| Short-control exact retrieval | **PASS** | 3/3; kept separate from long-range results |
| Checkpoints and recovery | **PASS** | 107/107 verified; restore and one-token continuation succeeded |
| MathMesh governance | **PARTIAL** | Limits unchanged and oversize requests denied; no per-segment admission/settlement evidence for local inference |
| Five-component event flow | **PARTIAL** | Native Zeta→Recall/System-Stability delivery verified; MathMesh/RAG exercised in separate live controls |
| RAG citations | **PASS for short controls** | 3/3 source hashes and deterministic citation releases; 200K-checkpoint RAG accuracy not tested |
| Thermal/clock metrics | **NOT TESTED** | No temperature/cooling sensors or CPU clock measurement available |

## Experiment and measurement

- **Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`
- **Revision:** `a10cc1512eabd3dde888204e902eca88bddb4951`
- **Weight SHA-256:** `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e`
- **Tokenizer SHA-256:** `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`
- **Hardware/runtime:** CPU-only Codespace, 4 logical CPUs, 2 PyTorch threads,
  float32; same allocation and device as baseline. GPU was unavailable.
- **Workload:** 200,000-token stream, identical to baseline by SHA-256:
  `973eaad60b58619a6bbd74a1822c5d2cee6cf68bc9c7004a9beaca1318ac2ca0`.
- **Measurement method:** tokens/sec = processed tokens / prefill seconds.
  Model loading and post-prefill evaluation are excluded from this metric;
  total elapsed runtime is reported separately.
- **Run timestamps (UTC):** started `2026-12-03T14:04:53.802779+00:00`;
  completed `2026-12-03T14:30:18.980971+00:00`.

## Baseline versus optimized

| Measurement | Baseline | Optimized | Actual improvement |
|---|---:|---:|---:|
| Tokens/sec (prefill-only) | 9.463 | 156.366 | 16.524×; +1,552.4% |
| Total runtime | 21,419.85 s | 1,525.18 s | 14.044× faster; −19,894.67 s |
| Peak process RSS | 3,496.32 MiB | 3,516.58 MiB | +20.27 MiB (+0.58%) |
| Average CPU use (one-core scale) | 193.65% | 191.82% | −1.84 percentage points |
| Exact long-range retrieval | 0/3 | 0/3 | No improvement |
| Citation accuracy | Not measured | 3/3 short-context controls | Not comparable; 200K RAG accuracy not tested |
| Checkpoint integrity | Final checkpoint valid | 107/107 verified; restore/continue passed | Increased checkpoint coverage; both passed |

Optimized prefill took 1,279.05 seconds. The 1,525.18-second complete process
runtime includes model load and evaluation; its end-to-end rate is 131.13
tokens/sec. Therefore, the 150-token/sec target is met only under the
prefill-only metric that was also used for the baseline.

Both runs retained 128 cache positions (the initial and recent position ranges)
and reported a 10,518,528-byte cache footprint. This experiment did not reduce
that measured cache footprint. The optimized run used 1,202 forward calls for
the 200,000-token stream, versus 200,000 baseline calls.

## Optimizations and resource results

Applied changes were causal blockwise KV-cache processing with a 175-token
maximum block, sequential ordering, 6,000-token logical segment boundaries,
and native event delivery from Zeta to Recall and System-Stability. The 175-token
block size came from the System-Stability recommendation and passed the
preflight parity check. MathMesh's 6,000-token request ceiling and 40,000-token
window were not changed.

- **Segments:** 34 contiguous logical segments; 33 at 6,000 tokens and a final
  2,000-token segment. Maximum physical model block: 175 tokens.
- **Memory:** 3,516.58 MiB process peak RSS; minimum available host memory
  observed by the monitor: 7,964.54 MiB. GPU memory: unavailable.
- **CPU:** 191.82% average on a one-logical-CPU scale (about 48.0% of the
  four-CPU allocation); System-Stability checkpoint samples averaged 189.46%
  and peaked at 194.59%.
- **Disk/I/O:** minimum free disk during the run was 1,772,589,056 bytes
  (about 1.65 GiB). Final process I/O counters were 57,344 bytes read and
  1,143,521,280 bytes written; baseline process I/O was not recorded.
- **Disk after cleanup:** 2,168,922,112 bytes free (about 2.02 GiB, 94% used)
  after removing the inactive environment and temporary runtime files.
- **Forward-block latency:** across 1,202 measured calls, mean 1.020 s,
  median 1.048 s, range 0.092-1.709 s. Comparable baseline per-call latency
  was not recorded. The three separate grounded short-control request
  latencies were 12.94-13.44 s; they are not 200K-run latency measurements.
- **Low-disk response:** an inactive, regenerable prior virtual environment
  was removed, reclaiming approximately 1.2 GiB. Baseline results, checkpoints,
  and the pinned model cache were preserved.
- **Unavailable:** CPU clock, temperature/cooling, and GPU metrics. System
  pressure counters were captured before the run, but not sampled throughout
  the benchmark; no runtime throttling series is claimed.
- **Session timeout:** the Codespace/session timeout setting was not changed.

## Retrieval, Recall, and RAG

| Position | Fact position | Long-range exact match | Separate short-control exact match |
|---|---:|---:|---:|
| Beginning | 128 | 0/1 | 1/1 |
| Middle | 100,000 | 0/1 | 1/1 |
| End | 199,000 | 0/1 | 1/1 |
| **Total** | — | **0/3** | **3/3** |

The baseline also scored 0/3 on long-range retrieval and 3/3 on short controls.
The benchmark cache did not retain the tested facts at their query time; the
model returned no exact answer. These results do **not** establish reliable
200K retrieval.

Recall received all 1,314 source events emitted during the benchmark stream,
with zero missing source event IDs. A further 375 Zeta events from the three
short-context controls were verified in both Recall and System-Stability. The
live controls preserved/retrieved their facts, but they used fresh short
prompts rather than loading the 200K checkpoint.

Deterministic RAG returned three source records; all three source hashes matched
and all three citation-check releases passed. Those were separate
short-context controls, not retrievals against the 200K checkpoint. RAG used
`use_cache=false`; cache hits and misses were not exercised.

## MathMesh governance

The 6,000-token per-request ceiling and 40,000-token window remained unchanged.
MathMesh denied the 164,907-token full-context reservation and a separate
6,256-token oversized request. An unauthorized permissions action was also
denied. Three separate short-context retrieval controls were admitted and
settled at 107 estimated tokens each; the usage source was marked as an
estimate.

The 200K local inference stream was recorded as 34 logical segments aligned to
the 6,000-token ceiling, but those local model segments did not each pass through
MathMesh admission and settlement. Accordingly, the audit does not claim
per-segment authorization or complete governor enforcement for the benchmark
stream. The MathMesh audit chain verified; opaque admission-ticket values were
redacted from the exported evidence.

## Five-repository integration and provenance

All records use the shared experiment ID above. The synthetic 10-event
connectivity probe is only a service-connectivity check, not evidence of full
integration. Stronger live evidence is:

- **Native during the stream:** 1,314 Zeta source events delivered to Recall and
  1,314 to System-Stability, with no missing source IDs.
- **Live short controls:** 375 additional Zeta events delivered to each of
  Recall and System-Stability; MathMesh admissions/settlements and RAG
  source/citation checks occurred through their live local APIs.
- **Limitation:** MathMesh and RAG were not on the per-block inference path for
  the 200K local run. Five-component activity throughout every benchmark block
  is therefore **not** claimed.

### Repository HEAD commits at run start

| Repository | HEAD commit |
|---|---|
| Zeta Scaling Toolkit | [`0a1446938a600eeb5c449a185a48b4350af8cf8e`](https://github.com/Slangy0-AFK/zeta-scaling-toolkit/commit/0a1446938a600eeb5c449a185a48b4350af8cf8e) |
| Recall | [`b5d516ea0e5a36156e716d29cb39a26d8c88d613`](https://github.com/Slangy0-AFK/Recall-/commit/b5d516ea0e5a36156e716d29cb39a26d8c88d613) |
| MathMesh Governor | [`4ef77424b7ef4c5b131f558e85fa1eae24d890ab`](https://github.com/Slangy0-AFK/mathmesh-governor/commit/4ef77424b7ef4c5b131f558e85fa1eae24d890ab) |
| System-Stability Toolkit | [`9e7a254ee9607b23ae35b756110d3713ad0dac45`](https://github.com/Slangy0-AFK/System-Stability-Toolkit/commit/9e7a254ee9607b23ae35b756110d3713ad0dac45) |
| Deterministic RAG Governor | [`f555c48810b0da00209121f8b6d296cbd6389f78`](https://github.com/Slangy0-AFK/deterministic-rag-governor/commit/f555c48810b0da00209121f8b6d296cbd6389f78) |

These are HEAD hashes, not commits containing this report. All five worktrees
had uncommitted changes before report creation. The reports are local
working-tree additions; no commits or pushes were made.

### Detailed reports

- [Zeta Scaling Toolkit report](./REPORT.md)
- [Recall report](file:///home/codespace/.copilot/session-state/a48239d2-da01-40ea-82cc-08a41a8f5cea/files/component-worktrees-20261203/Recall-/reports/200k-blockwise-15x-20261203/REPORT.md)
- [MathMesh Governor report](file:///home/codespace/.copilot/session-state/a48239d2-da01-40ea-82cc-08a41a8f5cea/files/component-worktrees-20261203/mathmesh-governor/reports/200k-blockwise-15x-20261203/REPORT.md)
- [System-Stability Toolkit report](file:///home/codespace/.copilot/session-state/a48239d2-da01-40ea-82cc-08a41a8f5cea/files/component-worktrees-20261203/System-Stability-Toolkit/reports/200k-blockwise-15x-20261203/REPORT.md)
- [Deterministic RAG Governor report](file:///home/codespace/.copilot/session-state/a48239d2-da01-40ea-82cc-08a41a8f5cea/files/component-worktrees-20261203/deterministic-rag-governor/reports/200k-blockwise-15x-20261203/REPORT.md)

## Tests and limitations

The final focused Zeta validation was:

```sh
python -m pytest -q tests/test_properties.py tests/test_smollm2_compat.py tests/test_smollm2_experiment.py tests/test_coordinated_preflight.py tests/test_integration_connections.py tests/test_live_coordinated_run.py tests/test_native_events.py
```

Result: **370 passed, 1 skipped**. Ruff passed for the benchmark and integration
files. Component-specific full unit suites for the other four repositories
were not run as part of this final audit.

## Evidence

Raw evidence is in the local session evidence bundle:

`/home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/`

- [Run manifest](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/experiment_manifest.json)
- [SHA-256 artifact index](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/artifact-hashes.json)
- [Final cleanup evidence](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/cleanup-evidence.json)
- [Preflight evidence](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/preflight_evidence.json)
- [Measured resource results and segment accounting](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/resource-results.json)
- [Per-checkpoint progress and hashes](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/progress.jsonl)
- [Retrieval results](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/retention-results.jsonl)
- [Checkpoint recovery evidence](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/checkpoint-recovery.json)
- [Cross-repository event-flow audit](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/integration/event-flow-audit.json)
- [Recall/System-Stability live controls](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/integration/live-controls/master_results.json)
- [MathMesh audit export](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/integration/mathmesh-audit-export.json)
- [RAG audit export](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/integration/rag-audit-export.json)
- [Validated comparison](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/validated-results.json)
- [Pytest output](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/test-validation.log)
- [Ruff output](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/ruff-validation.log)

The original baseline evidence remains at
`/home/codespace/.copilot/session-state/a48239d2-da01-40ea-82cc-08a41a8f5cea/files/zeta-200k-restart-20261202/`.
Its six tracked artifact hashes are recorded in the experiment manifest. The
runner-generated `FINAL_REPORT.md` was left unchanged; this master report is
the consolidated audit with retrieval, governance, and integration
qualifications.
