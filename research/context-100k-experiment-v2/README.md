# SmolLM2 100K position-extension experiment (v2)

This directory contains an isolated Transformers 5 compatibility port and a
reproducible, contiguous 100,000-token experiment using
`HuggingFaceTB/SmolLM2-360M-Instruct`. The original 8,192-position adapter and
the earlier integration work are not modified by this experiment.

The refreshed actual-model preflight passed under the pinned CPU-only runtime.
The contiguous run is separate from the synthetic high-position probe; check
`CORRECTNESS_RESULTS.json` for the latest gate state and `FINAL_REPORT.md` for
the completed experiment results.

The latest 512-token production-runner recovery control verified four
governed forwards, cross-system event coverage, per-forward resource samples,
3/3 exact extractive answers and citations, and its SHA-256 evidence indexes.
It used test-only overrides for correctness gates and model evaluation. A
subsequent real correctness-gate control was interrupted before completion.
The requested governed 200K benchmark has not started; the launch and
governed-resume guards remain enabled.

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
stream, and checkpoint provenance before proceeding. When a progress record
contains a checkpoint SHA-256, it must also match before the checkpoint is
loaded; older records without a hash retain their existing provenance checks.

The runner also accepts `--target-tokens` and `--fact-positions`. For example,
to run a new 200,000-token stream with facts near the beginning, midpoint, and
end, use `--target-tokens 200000 --fact-positions 128 100000 199000` and a new
durable output directory once the launch gates described below are resolved.
Do not use `/tmp` as the sole evidence or checkpoint store. The native adapter remains limited to 8,192
positions; the opt-in experimental adapter uses native, unscaled RoPE beyond
that limit and does not establish native 200K model support. The preflight
verifies both the original limit rejection and a real-model forward at the
requested final position before streaming the contiguous context. A 200K run
creates exact requested-stage checkpoints at 50K, 100K, 150K, and 200K, as well
as periodic checkpoints. `--checkpoint-interval` sets the positive interval
in tokens (default 2,048); a larger interval reduces storage at the cost of
more lost progress after an interruption. Stage checkpoints remain enabled.
Changing this interval does not integrate MathMesh or RAG into the runner.
The report scores exact answers only when the decoded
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
### MathMesh governance for 200K execution

200K execution is currently blocked until the full-stream RAG and five-system
evaluation are integrated and verified. For a smaller governed test, the runner
requires `--mathmesh-source`, `--mathmesh-url`, and
`--mathmesh-agent-id` for 200K targets. Set `MATHMESH_EMAIL`,
`MATHMESH_PASSWORD`, `MATHMESH_AGENT_KEY`, `DATABASE_URL`, and
`HARNESS_SIGNING_SECRET` in the environment. The agent must already be
authorized for `zeta_retrieval`. Every model forward is admitted and reserved
before execution, then settled; cached context is conservatively included in
the reservation. Repeated actions wait for the MathMesh rate window. Local
accounting is conservative, not provider-reported usage. Governance events are
written to `mathmesh-forward-events.jsonl`, including input counts, admission
ticket hashes and reservation timings. The runner reauthenticates before the
server's 12-hour session expires; it does not extend that session limit.
The default block size remains 175. `--block-size` can explicitly select up to
512; a short pinned-model governed parity control passed, but this does not
establish 200K stability or remove the launch guard. Each block still requires
its own admission and settlement.

Governed event logs record both requested and actual scheduler waits. Completed
run reports distinguish prefill excluding scheduler waits, model-forward-only
throughput, and end-to-end throughput through retrieval and verification.
These are compared with the historical prefill baseline, whose measurement
scope differs; external service startup and report-file writing are excluded.
System-Stability samples every completed or failed governed model forward,
correlated to its MathMesh event and block ID, as well as stream blocks,
checkpoints and terminal events. These samples are not continuous telemetry.
Governed checkpoints are stored under their attempt directory and are created
without replacing an existing file. The governed native-prefix control limits
its prefix to fit the 6,000-token request ceiling, including reserved output
and query decoding; its results are marked `governed_context_limited`. This
shorter control is not directly comparable to the historical native prefix.

With `--rag-url` and `RAG_OPERATOR_KEY`, the runner can index the complete
token stream in the local RAG service and evaluate position-blind identifier
queries against separately retained ground truth. Token chunks are verified
against the pinned tokenizer, and returned source spans and manifest hashes
are checked independently. The answers are extracted from retrieved text,
not generated by the model. RAG integration requires MathMesh, Recall, and
System-Stability options as well.

For evidence preservation, `--rag-db` identifies the isolated SQLite database
used by the RAG service. It must be outside the output directory and contain
only this experiment's stream. The runner verifies a consistent SQLite backup,
including the stored token and manifest hashes and the search text, after
indexing and again at successful completion. It then writes five component
reports and a verified `SHA256SUMS` index. These finalization paths have focused
tests but have not yet been exercised by a complete production 200K run.
External service startup and final report/index creation are not included in
the reported end-to-end runner time.

`--seed` selects the fact-generation seed (the historical default is unchanged);
new runs save a separate `ground-truth.json` with the actual token spans.
`independent_plan.py` supplies distinct target positions for five seeds and
checks the actual generated records for reuse and position-range coverage.
These helpers are not yet wired into a five-run orchestrator.

Governed checkpoint resume and 200K execution remain disabled until production
recovery and durable storage are verified. The short controlled recovery tests
and prepared datasets do not establish a completed governed 200K run.
