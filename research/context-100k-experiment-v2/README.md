# SmolLM2 100K position-extension experiment (v2)

This directory contains an isolated Transformers 5 compatibility port and a
reproducible, contiguous 100,000-token experiment using
`HuggingFaceTB/SmolLM2-360M-Instruct`. The original 8,192-position adapter and
the earlier integration work are not modified by this experiment.

The refreshed actual-model preflight passed under the pinned CPU-only runtime.
The contiguous run is separate from the synthetic high-position probe; check
`CORRECTNESS_RESULTS.json` for the latest gate state and `FINAL_REPORT.md` for
the completed experiment results.

The separately authorized fresh run
[`zeta100k-fresh-20261117-5bc2985bbe99`](../zeta100k-fresh-20261117-5bc2985bbe99/FINAL_REPORT.md)
completed 100,000 contiguous tokens with a 64-sink plus 64-recent cache and
10.7199 tokens/s measured stream throughput. All 56 checkpoints and their
provenance/cache state were verified. Its synthetic long-range retrieval
result was 0/8 exact matches; the run is not evidence of general retrieval
quality or a full-run speedup over a matched baseline. Do not rerun this
completed run ID.

## Integration connection checks

`connection_check.py` checks the existing component interfaces without loading
the model or starting an evaluation. It uses Recall's adapter observation
mechanism and writes a new `events.jsonl` journal with schema version,
event ID, experiment ID, action ID, component, operation, status, UTC timestamp,
origin, and details. One combined check uses the same experiment and action IDs
for every component. Each event identifies the Zeta bridge as its origin;
Recall observations are not represented as native component events.

The bridge handles these interface differences:

| Component | Existing interface and integration limit |
|---|---|
| Recall | Its adapter expects MathMesh health `status: ok`, but the running service returns `ok: true`. Its cache check uses `HF_HOME/hub`; set `HF_HOME` to the actual cache root. The bridge verifies the pinned model, tokenizer, and config hashes and passes that root to Recall's check. |
| Zeta | Recall's adapter checks the public attention/cache package; it does not connect its runner protocol to this directory's experimental model runner. The health check does not perform inference or pass a native event to Zeta. |
| MathMesh | The bridge uses `GET /api/health`, authenticated `recordAudit`, audit readback, and `verifyAuditChain`. It maps the experiment ID to `session_nonce` and the action ID to `action`. The client-submitted audit is observational, not a server-enforced permission decision. |
| System-Stability-Toolkit | The documented CLI accepts a workload scale and returns advisory limits, not events or live resource monitoring. Recall records the result; no recommendation is applied. |
| Deterministic RAG | This service exposes `/readyz`, not Recall's expected `/ready`. Its `/govern` requires supplied `answer` and `source_chunks`, unlike Recall's query-only adapter. The bridge sends a unique synthetic source and answer, checks the returned decision and native SQLite audit row, and maps the IDs to `request_id`. This is not retrieval or model inference. |

Run individual checks first, then `--component all`. Provide local loopback
services, the local RAG database belonging to that service, and operator
credentials via `MATHMESH_EMAIL`, `MATHMESH_PASSWORD`, and `RAG_OPERATOR_KEY`.
Use an unused output directory for each invocation:

```bash
python research/context-100k-experiment-v2/connection_check.py \
  --recall-source /path/to/recall \
  --stability-source /path/to/stability \
  --hf-home /path/to/huggingface-cache-root \
  --mathmesh-url http://127.0.0.1:18321 \
  --rag-url http://127.0.0.1:18322 \
  --rag-db /path/to/rag.sqlite \
  --output-dir /path/to/new/evidence-directory \
  --component all
```

The RAG check registers a test agent and writes synthetic audit/cache data;
use an isolated test service. The bridge stores native MathMesh and RAG audit
records and verifies their IDs and chains during the check. Zeta and Stability
do not accept native shared events: their correlation is a Recall/bridge
observation, not a native audit. The journal is not tamper-proof. A passing
connection check does not establish a governed retrieval pipeline, model
inference, security testing, or readiness for the 200K request. The existing
MathMesh request budget remains enforced.

## Reproduce or resume

Install the exact hashed runtime dependencies:

```bash
python -m pip install --require-hashes \
  -r research/context-100k-experiment-v2/requirements-lock.txt
```

Download or provide the model snapshot at revision
`a10cc1512eabd3dde888204e902eca88bddb4951`, then run:

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
python research/context-100k-experiment-v2/run_experiment.py \
  --snapshot /path/to/pinned/model/snapshot \
  --output-dir research/context-100k-experiment-v2 \
  --max-seconds 43200 \
  --min-available-mib 1024 \
  --resume
```

`--resume` starts from the preflight artifacts when no progress exists, or
restores the latest validated checkpoint after an interrupted/incomplete run.
Completed runs are not repeated. The runner validates model, tokenizer, corpus,
stream, and checkpoint provenance before proceeding.

The runner also accepts `--target-tokens` and `--fact-positions`. For example,
to run a new 200,000-token stream with facts near the beginning, midpoint, and
end, use `--target-tokens 200000 --fact-positions 128 100000 199000` and a new
output directory under `/tmp`. The native adapter remains limited to 8,192
positions; the opt-in experimental adapter uses native, unscaled RoPE beyond
that limit and does not establish native 200K model support. The preflight
verifies both the original limit rejection and a real-model forward at the
requested final position before streaming the contiguous context. A 200K run
creates exact requested-stage checkpoints at 50K, 100K, 150K, and 200K, as well
as periodic checkpoints. The report scores exact answers only when the decoded
answer equals the stored value, reports long-range accuracy for facts more
than 8,192 tokens from the query, and groups position accuracy by the beginning,
middle, and end thirds of the stream.

## Artifacts

- `compat_adapter.py`: Transformers 5.23 cache API port.
- `run_experiment.py`: correctness gates, streaming/checkpoint runner,
  retention queries, native-prefix baseline, resource capture, and report
  generation.
- `requirements.in` and `requirements-lock.txt`: direct pins and hashed
  transitive runtime dependencies.
- `CORRECTNESS_RESULTS.json`: actual-model and contiguous-run gate status.
- `dependency-audit.json`: pip-audit result and unsupported-package note.
- `progress.jsonl`, `checkpoints/`, `retention-results.jsonl`,
  `native-baseline.jsonl`, and `resource-results.json`: generated run records.
- `FINAL_REPORT.md`: generated outcome, retrieval table, baseline limits, and
  measured resource results.

The two `*.pre-cpu-wheel.*` files preserve the superseded preliminary preflight;
they are not evidence for the final CPU-only run.

See `EXPERIMENT_PROTOCOL.md`, `ENVIRONMENT.md`, `PROVENANCE.md`, and
`COMPATIBILITY_REPORT.md` for the protocol, pinned environment, artifact
hashes, and security/compatibility caveats.
