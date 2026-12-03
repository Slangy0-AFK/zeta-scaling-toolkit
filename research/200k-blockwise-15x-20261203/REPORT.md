# Zeta Scaling Toolkit — 200K Experiment Report

**Experiment ID:** `c7cfe2d84e604d2bbd407578f860ce6d`  
**Component status:** **PARTIAL** — processing and checkpoints passed; long-range
retrieval failed and the governor did not admit each local inference segment.

## Zeta results

- Pinned model: `HuggingFaceTB/SmolLM2-360M-Instruct`,
  revision `a10cc1512eabd3dde888204e902eca88bddb4951`.
- Weight SHA-256: `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e`.
- 200,000 tokens processed; final position 199,999; 1,202 actual stream
  forward calls.
- Causal blockwise KV-cache path, 175-token maximum block, sequential
  processing, and 34 logical segments (maximum 6,000 tokens) were used.
- Baseline/optimized prefill throughput: 9.463 / 156.366 tokens/sec
  (**16.524×**). Total runtime: 21,419.85 / 1,525.18 seconds (**14.044×**).
- Peak RSS: 3,496.32 / 3,516.58 MiB. Cache footprint and retention remained
  10,518,528 bytes and 128 positions.
- 107 checkpoints passed hash/metadata validation. The final checkpoint
  restored at position 200,000 and continued one token to 200,001; that probe
  is excluded from benchmark metrics.

## Accuracy and limits

Long-range exact retrieval was **0/3** at positions 128, 100,000, and 199,000;
separate short-prompt controls were **3/3**. The baseline also scored 0/3 and
3/3 respectively. This does not demonstrate reliable 200K retrieval.

The 156.366-token/sec result uses the same prefill-only method as baseline.
Complete-process end-to-end throughput was 131.13 tokens/sec. MathMesh's
6,000-token ceiling was unchanged and oversized requests were denied, but the
local inference segments did not each pass through MathMesh admission and
settlement. Governance for the full local stream is therefore **PARTIAL**, not
claimed as fully authorized.

## Validation and evidence

Focused Zeta tests: **370 passed, 1 skipped**. Ruff: **PASS**. Reproducible
commands and logs are in the [master report](./MASTER_REPORT.md).

Raw evidence: [resource results](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/resource-results.json),
[progress/checkpoint hashes](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/progress.jsonl),
[recovery](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/checkpoint-recovery.json),
[retrieval](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/retention-results.jsonl),
and [validated comparison](file:///home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/200k-blockwise-baseline-stream-preflight-20261203/validated-results.json).

See the [master report](./MASTER_REPORT.md) for all five repository commits,
cross-component event flow, resource measurements, and detailed limitations.
