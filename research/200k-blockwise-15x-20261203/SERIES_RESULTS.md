# 200K retrieval test series

## Production runner and resource monitoring update — 2026-12-03

**Requested full 200K run: not started.** The 200K and governed-resume
guards remain in force pending the real governed correctness gates and launch
verification. The historical baseline and 16.52x optimized evidence remain
preserved.

A production-runner recovery control with a 16 MiB persistent reservation
processed 512 tokens, was killed after a settled 128-token checkpoint, and
resumed in a new process. It verified four admissions and settlements, one
server-enforced denial, and 3/3 exact extractive answers with correct
citations. The latest repetition additionally verified that each governed
forward had a correlated System-Stability resource sample:
`/workspaces/200k-production-runner-control-20261203T192349Z/`.
Correctness gates and model retention/native evaluation were overridden in
this control; it does not demonstrate recovery during an unsettled forward or
power loss, or establish a 200K result.

The runner now allocates a real disk reservation and checks free-space
headroom. A 384 MiB reservation was successfully allocated and released in a
separate storage test. Thirteen expected checkpoints require approximately
136.4 MB based on the observed checkpoint size, excluding the RAG database,
logs, snapshots, replayed work and safety headroom. Available space fluctuates
in this shared filesystem; allocation is not protection against concurrent
disk consumption.

An unmodified 200K-position correctness-gate control was interrupted before
completion after 54 settled forwards and 54 correlated resource samples. Its
final audit, RAG retrieval and correctness result were not completed. Its
preserved evidence and verified SHA-256 index are at
`/workspaces/200k-governed-correctness-control-20261203T192649Z/`.
It is not a full stream inference run. No fully governed 200K throughput or
retrieval accuracy has been measured.

GitHub documents a 12-hour maximum Codespace lifetime, and the current
Codespace also has a 30-minute idle timeout. The remaining lifetime is shorter
than the governed workload's estimated duration. An unattended, safely
recoverable restart path has not been verified; the launch guard remains.

## Single-run recovery update — 2026-12-03

**Requested full 200K run: not started.** The previous baseline and 16.52x
optimized result remain preserved; neither establishes governed 200K retrieval.

The runner now has fail-closed handling for recorded interrupted scheduler
waits, five component-report generation, and a complete SHA-256 index writer.
An online SQLite backup verifies token coverage, source manifest and search
text before retaining the RAG database; it was tested on the preserved 200K
stored-source database. This is a storage/integrity test, not model inference.
Fifty-nine focused tests passed. The report/index finalization and actual
production resume paths have not yet been exercised in a full live runner.

A five-system process-recovery control processed 512 tokens, saved a checkpoint
at 384, and killed its first process after settlement. A separate process
restored the checkpoint, observed one server-enforced denial and a 60.5-second
wait, completed the stream, and returned 3/3 exact extractive answers with
3/3 correct citations. This tests an abrupt stop **after settlement**, not a
crash during inference or a power failure. Its evidence index was verified at
`/workspaces/200k-process-recovery-control-20261203T184554Z/`.
An earlier process-recovery control failed because the new RAG client was not
re-indexed; that failure is preserved at
`/workspaces/200k-process-recovery-control-20261203T183717Z/`.

The runner now reconciles per-attempt evidence, counts replayed physical work
separately, persists run and prefill start times, and writes final MathMesh
snapshots under the attempt directory. Cross-attempt coverage also verified
against both attempts in the real recovery control. Fifty-five focused tests
passed, but these paths have not been verified through the production runner's resume path.
Interrupted waits without a recorded completion remain fail-closed. The launch
and governed-resume guards remain enabled.

The workspace had 1,297,776,640 bytes available at the latest measurement.
Thirteen planned checkpoints at the previously observed 10,492,800 bytes each
require 136,406,400 bytes before stream data, logs, audit snapshots, RAG
database, possible replay evidence, and safety headroom. The prior optimized
run's total evidence occupied 1,129,190,848 bytes; its layout differs, so it
is not a proven estimate for the new run. Sufficient durable capacity and
headroom are not established in this shared environment.

The available Codespace machine choices both provide 32 GB of storage; the
large `/tmp` filesystem is not a verified durable evidence location. Remaining
gates: exercise the actual production restart and finalization paths, establish
a defensible storage budget and durable location, and verify the final
evidence index and reports. The reported end-to-end runner timing explicitly
excludes external service startup and final report/index creation. No governed
200K throughput or retrieval accuracy has been measured.

## Governed timing and larger-block control — 2026-12-03

**Five-run benchmark: 0/5 started.** The previous 16.52x comparison remains
preserved; all 145 files in its SHA-256 index were verified.

A new live, five-system control used one 512-token inference block followed
by three 175/175/162-token blocks over the same 512-token source. All four
forwards were individually admitted, reserved and settled. The largest
reservation was 1,419 tokens, below the unchanged 6,000-token request limit.
The 512-token logits and retained cache matched the smaller-block path within
the configured tolerances; maximum absolute logit difference was 0.000023604.
Recall and System-Stability coverage verified, including six resource samples;
the extractive RAG control returned 3/3 exact answers and citations.

The control processed **1,024 tokens of model work on the same 512-token
source**, not 1,024 independent stream tokens. The following measurements
are therefore short-test observations, not results from a 200K run:

| Metric | Measurement | Versus historical 9.4631 tokens/s prefill |
|---|---:|---:|
| Prefill excluding recorded scheduler waits | 104.36 tokens/s | 11.03x |
| Model forwards only | 161.14 tokens/s | 17.03x |
| Governed end-to-end through retrieval and verification | 15.38 tokens/s | 1.63x |

The control included a measured 52.96-second loop-window wait. End-to-end
timing included model/service startup, admission, settlement, waits, RAG and
audit verification, but excluded summary/index writing. These timing scopes
differ from the historical prefill-only baseline. No 15x governed end-to-end
result is claimed.

The runner now records completed scheduler waits and reports separate
wait-excluded prefill, model-only and governed end-to-end rates. It samples
System-Stability on each stream block and terminal event; this is event-based,
not continuous telemetry. A block size up to 512 is opt-in; the 175-token
default is unchanged. The short parity control does not establish 200K
stability, and the 200K and governed-resume launch guards remain in place.
Admission and settlement remain per forward; authentication is reused only
within its existing session lifetime. A budget denial currently waits a
conservative full window, so finer expiry-aware scheduling remains unverified.
The focused regression suite passed 50 tests; Ruff and Pylance syntax checks
passed.

The control's raw logs, ground truth, RAG evidence, audit snapshot and SHA-256
index are at `/workspaces/200k-larger-block-parity-control-20261203T182749Z/`;
all hashes verified. Production process-boundary recovery, complete
cross-attempt evidence, five-run orchestration and sufficient durable capacity
remain unverified. No full benchmark may start until those gates pass.

## Recovery and prepared-source update — 2026-12-03

**Five-run benchmark: 0/5 started.** Five private, independently seeded
200,000-token streams have been prepared and their SHA-256 index verified.
Their 25 facts and actual token spans are distinct across runs. Preparation did
not perform 200K model inference.

| Control | Observed result | Limitation |
|---|---|---|
| Five-system bounded forward | 384 model tokens, three separately admitted and settled blocks | Not a 200K model run |
| Prepared run-1 stored source | 5/5 exact extractive answers and citations; beginning 1/1, middle 1/1, end 1/1, intermediate 2/2; no missing, incorrect, fabricated or citation failures | RAG-only; model did not process the stream |
| Injected governance failure | One completed forward, one conservatively settled failed forward, one denial; authoritative audit reconciliation passed | One model token; injected failure, not an outage |
| Checkpoint control | Checkpoint at 128; restored and processed 384 total tokens in three admitted and settled blocks; RAG 3/3 | Controlled in-process restart, not an actual process crash or production resume |

The prepared-source index took 0.746 seconds; this is not model prefill
throughput. The stored-source and control evidence directories have verified
SHA-256 indexes. See the private directories
`/workspaces/200k-independent-datasets-20261203T1741Z/`,
`/workspaces/200k-bounded-integration-20261203T1754Z/`,
`/workspaces/200k-governance-failure-control-20261203T1754Z/`,
`/workspaces/200k-five-system-recovery-control-20261203T1800Z/`, and
`/workspaces/200k-prepared-rag-control-20261203T1800Z/`.

The runner now uses attempt-specific, non-overwriting checkpoint files for
governed runs. A checkpoint-history validator checks progress positions,
hashes and matching Zeta block/save events, but is not yet wired into
production resume. A governed native-prefix control now reserves room for the
query and decoding under the unchanged request ceiling; it explicitly marks
the shortened prefix and is not comparable to the historical native prefix.
These changes passed focused automated tests; the new native-prefix path has
not been exercised against live MathMesh. The focused suite passed 47 tests,
Ruff and `git diff --check` passed, and their logs and SHA-256 index are in
`/workspaces/200k-runner-validation-20261203T181304Z/`.

**Remaining launch blockers:** production cross-attempt recovery and locking,
five-run orchestration and per-run durable evidence preservation are not
verified. The 200K and governed-resume guards remain enabled. Workspace free
space was approximately 1.40 GB; another filesystem has free capacity, but its
persistence and suitability for private evidence have not been established.
Historical evidence used about 1.13 GB for one run, so five complete runs
cannot safely be assumed to fit. No 15x governed throughput has been measured.

## Launch fixes — 2026-12-03

**Status: 0/5 runs started.** Checkpoint restoration now checks a recorded
SHA-256 before loading, and new checkpoints are flushed before their progress
records are appended. A small-model checkpoint continuation test passed.
This does not establish governed recovery: interrupted admissions, reservations,
server audit reconciliation and rate-window state still need verification.

MathMesh event records now include input counts, ticket hashes and reservation
timings; Zeta block events carry the corresponding completed MathMesh block
identifier. The runner reauthenticates before the server's 12-hour session
expires without extending the limit. **38 focused tests passed** and Ruff
passed. These tests are not a five-system 200K run.

At this point, independent five-run orchestration, complete cross-system audit
readback, governed interruption/recovery and sufficient durable evidence
storage were unverified. The 200K and governed-resume guards remained enabled.
The native baseline also required a compliant governed path; the later update
above describes the shorter, separately labeled control.

The workspace had approximately 1.47 GB free. With a 25,000-token interval,
the planned periodic and stage checkpoints comprise 13 distinct checkpoints
per run. At the observed historical checkpoint size of 10,492,800 bytes,
those files alone project to approximately 682,032,000 bytes for five runs;
stream data, indexes, logs, database growth, backups and headroom are not
included or measured. This estimate does not establish sufficient capacity.
The large `/tmp` filesystem is not a durable sole copy, and persistence of the
separate platform-managed shared mount has not been established.

At the preserved 9.4631 tokens/sec baseline, 15x would require processing
200,000 tokens in about 1,409 seconds. The unchanged 40,000-token rolling
hourly budget and per-block minimum input accounting prevent one authorized
agent from processing all 200,000 input tokens within that first hour.
This is a policy-based feasibility observation, not a measured 200K result.

Focused test and lint logs and their verified SHA-256 index are in
`/home/codespace/.copilot/session-state/ac6f2494-b33e-4b33-b73e-66861ea0a4c8/files/launch-fixes-20261203/`.
No earlier evidence was replaced.

## Integration update — 2026-12-03

The later bounded integration test processed 384 tokens in three individually
admitted, reserved and settled model forwards. A separate complete 200K stored
source was searched: 4/4 extractive answers and source-span citations matched
independently retained ground truth. The model did **not** process that 200K
source. Short model throughput was 89.46 tokens/s over 4.2923 seconds; this is
not the five-run 200K or a sustained 15x result.

The runner now has per-forward MathMesh governance and an optional full-stream
RAG client, independently tested on a separate 200K stored source (4/4
extractive lookups and citations). An initial 0/4 client attempt exposed
duplicate identifier matches and was preserved; the corrected attempt passed.
This did not involve 200K model processing. The five-run orchestration is
incomplete, full Recall event coverage and governed checkpoint recovery are
unverified, and durable capacity
for five complete runs remains unconfirmed. Consequently all five benchmark
runs remain **not started**, and the runner now refuses 200K execution until
the missing integration is complete. See the private master harness report at
`/home/codespace/zeta-next-tests-20261203/updated-integration-20261203T1718Z/MASTER_HARNESS_REPORT.md`
and the reports in each component worktree.

One free-space measurement was 1,473,105,920 bytes. Five runs matching
the previous 1,129,190,848-byte evidence footprint would need 5,645,954,240
bytes, or 4,172,848,320 bytes more before headroom. The new checkpoint layout's
complete five-run footprint has not been measured.

The earlier preparation and throughput observations below describe their
original dates and should not be read as the present code status.

This local report collects the original 200K baseline, the last optimized
200K run, and results for five upcoming tests. It does not publish evidence
remotely or replace either historical report.

## Shared comparison

- Model: `HuggingFaceTB/SmolLM2-360M-Instruct`, revision
  `a10cc1512eabd3dde888204e902eca88bddb4951`, CPU, two PyTorch threads.
- Model weights SHA-256:
  `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e`.
- Historical 200,000-token input stream SHA-256:
  `973eaad60b58619a6bbd74a1822c5d2cee6cf68bc9c7004a9beaca1318ac2ca0`.
  Historical fact positions: 128, 100,000, and 199,000. The five requested
  independent runs require different seeds, facts, positions and stream hashes.
- Throughput is processed tokens divided by stream prefill seconds, excluding
  loading and evaluation. Fifteen times the baseline is **141.9463 tokens/sec**;
  the preceding experiment also used a separate 150 tokens/sec target.
- MathMesh's request ceiling remains 6,000 tokens and its window limit remains
  40,000 tokens. The historical baseline evidence does not establish that its
  local forwards were admitted by MathMesh.

## Historical results

| Metric | Original 200K baseline | Last optimized 200K run |
|---|---:|---:|
| Stream tokens / final position | 200,000 / 199,999 | 200,000 / 199,999 |
| Prefill throughput | 9.4631 tokens/sec | 156.3656 tokens/sec |
| Prefill speed relative to baseline | 1x | 16.5237x |
| Total elapsed | 21,419.85 sec | 1,525.18 sec |
| Model forward calls | 200,000 | 1,202 |
| Peak RSS | 3,496.32 MiB | 3,516.58 MiB |
| Exact retrieval across three facts | 0/3 | 0/3 |
| Exact retrieval beyond 8,192 tokens | 0/2 | 0/2 |
| Separate short-prompt controls | 3/3 | 3/3 |

The third fact was 959 tokens from its query, so it is included in the 0/3
all-position result but not the 0/2 result using a distance over 8,192 tokens.
The [previous master report](./MASTER_REPORT.md) describes all three as
long-range; the raw records support the distinction above.

The optimized run passed its prefill speed goal but did **not** establish
reliable 200K retrieval. Its end-to-end throughput was 131.13 tokens/sec.
MathMesh did not admit and settle each local inference segment, and RAG's
successful checks were separate short-context controls, not retrieval from the
200K checkpoint. Checkpoint integrity and the one-token recovery probe passed.

- [Original baseline report](file:///home/codespace/.copilot/session-state/a48239d2-da01-40ea-82cc-08a41a8f5cea/files/zeta-200k-restart-20261202/FINAL_REPORT.md)
- [Last optimized run and five component reports](./MASTER_REPORT.md)

## Preparation for the next run

- New experiment ID: `6c2e3a59f4a94382990e2b17afa7c23b`.
- The pinned model, tokenizer, config, and six historical baseline artifacts
  passed SHA-256 verification. A fresh correctness preflight passed and
  reproduced the baseline stream hash. No 200K benchmark has been started.
- Five-repository synthetic connection check: **PASS**. This checks
  connectivity and audit readback, not five-component activity on every
  inference block or 200K retrieval accuracy.
- MathMesh's unauthorized action was denied; its full-context reservation was
  blocked as expected by the unchanged 6,000-token ceiling. Its audit chain
  verified. The blocking result is not approval for the 200K request.
- Three live short-prompt controls using the pinned model were admitted,
  reserved, and settled by MathMesh; all three returned exact answers and
  passed RAG's citation release. The MathMesh and RAG audit chains were
  independently verified afterward. These controls do not load or retrieve
  from a 200K checkpoint.
- PostgreSQL, MathMesh, and deterministic RAG were started on local loopback.
  Recall and System-Stability are library callbacks rather than standalone
  services; their event delivery occurs when the runner is executing.
- Focused preparation checks: Zeta **36 passed**, Recall **1 passed**,
  MathMesh **25 passed**, System-Stability **1 passed**, and RAG **10 passed**.
  These are unit/integration readiness checks, not the five upcoming 200K
  results.
- Main filesystem free space was approximately 1.52 GiB after service startup,
  below the conservative 2 GiB preparation target. `/tmp` is larger but is
  temporary and must not be the only copy of experiment evidence.
- The runner does not route every inference segment through MathMesh admission
  and settlement, and does not query RAG against the 200K checkpoint. A
  synthetic connection check does not remove these limitations.
- MathMesh estimates tokens from characters and caps each agent at 40,000
  estimated tokens per 3,600-second window. A compliant 200K path needs
  bounded admissions and window-aware scheduling; its wall-clock throughput
  must include the resulting waits rather than being presented as model-only
  15x performance.

**Ready to launch a fully integrated 200K retrieval test: NO.** Resolve storage
headroom and the required MathMesh/RAG execution and evaluation path first;
then recheck live services and the 6,000-token policy. Do not overwrite or
reuse historical evidence.

Preparation evidence is private and separate from historical results:
[correctness preflight](file:///home/codespace/zeta-next-tests-20261203/200k-retrieval-6c2e3a59f4a94382990e2b17afa7c23b/runner/CORRECTNESS_RESULTS.json),
[synthetic connectivity](file:///home/codespace/zeta-next-tests-20261203/200k-retrieval-6c2e3a59f4a94382990e2b17afa7c23b/connection-check/events.jsonl),
and [governance preflight](file:///home/codespace/zeta-next-tests-20261203/200k-retrieval-6c2e3a59f4a94382990e2b17afa7c23b/governance-preflight/events.jsonl).
[Live short-control results](file:///home/codespace/zeta-next-tests-20261203/200k-retrieval-6c2e3a59f4a94382990e2b17afa7c23b/live-short-controls/master_results.json)
and [action log](file:///home/codespace/zeta-next-tests-20261203/200k-retrieval-6c2e3a59f4a94382990e2b17afa7c23b/live-short-controls/master_action_log.jsonl)
are stored separately.

## Governed throughput investigation

These are short prefill probes, not 200K retrieval runs. The pinned CPU model
processed four blocks per size from a common corpus prefix. One authorized
test identity and one action were used throughout, with a separate admission,
reservation, forward, settlement, and audit readback per block. The scheduler
waited for the three-actions-per-60-seconds rule. Model loading is excluded;
governed times include waiting, admission, reservation, inference, settlement,
and audit readback.

| Block tokens | Tokens sampled | Governed seconds | Governed tokens/sec | Inference-only tokens/sec | Wait seconds | Governance calls seconds | Audit readback seconds | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 175 | 700 | 62.29 | 11.24 | 157.08 | 55.19 | 2.62 | 0.030 | 2,568.34 |
| 512 | 2,048 | 66.56 | 30.77 | 147.39 | 50.07 | 2.57 | 0.028 | 2,568.34 |
| 1,024 | 4,096 | 82.91 | 49.40 | 109.27 | 42.81 | 2.56 | 0.054 | 2,748.04 |
| 2,048 | 8,192 | 139.63 | 58.67 | 76.75 | 30.28 | 2.54 | 0.073 | 3,543.84 |

These measurements are short and sequential; sample lengths and the amount
of inherited waiting differ, so they are not full-run performance results.
The best observed governed rate was **58.67 tokens/sec** (6.20x the historical
baseline), not 15x. Larger sizes produced finite logits in these short
samples but have not been validated for numerical parity or 200K stability.
Peak RSS is the process high-water mark, accumulated across the sequential
configurations, not a separately isolated peak for each size. The four-block
175-token sample includes an initial burst and is not inconsistent with the
long-run 8.77 tokens/sec conditional bound below.

MathMesh exposes no batch admission/settlement endpoint in the inspected
server, and an authenticated array request to the single-admission endpoint
returned HTTP 400. A batch that represented multiple forwards as one admission
would not meet the individual-authorization requirement. All 16 tested
blocks instead had unique consumed tickets, reservations and settlements,
three corresponding server audit events each, and 16/16 Recall and
System-Stability event deliveries. A separate cancellation before inference
was refunded and audited; an actual failed forward or per-item failure inside
a native batch was not tested. The audit chain verified.

The probe reserved conservatively for actual tokenizer inputs and limited the
entire sample to under 40,000 actual input tokens. It processed 15,036 actual
input tokens; the governor settled 12,600 **estimated** tokens under its
characters/4 policy. This difference is a real accounting limitation, not
proof that the governor billed exact model-token usage. The 6,000-token
request limit and 40,000-token window were not changed. The previous
full-context preflight's 164,907-token estimate included a 256-token output
allowance and was denied. If a single agent's per-block settlements exceed
40,000 estimated tokens in total, the rolling window alone prevents finishing
the stream before its first hour expires; 15x would require finishing 200,000
tokens in approximately 1,409 seconds. The actual sum of estimates for a
future segmented run remains unmeasured.

**Safest current configuration:** use the existing 175-token execution path
with individual admissions for further controlled probes rather than adopting
an unverified larger size. The existing 200K runner is not yet integrated
with those admissions, and this is not a viable 15x governed 200K
configuration. The 2,048-token sample
was fastest here, but numerical parity, full-stream resource behavior, exact
token accounting, and integrated per-block governance must be established
before considering it for the benchmark. Blocks above 2,048 were not tested:
the 2,048-token sample already reached a cumulative 3,543.84 MiB process
peak, and larger-block correctness and memory headroom are unproven in this
shared environment. No agent rotation, policy changes, or combined-forward
admissions were used.

[Raw probe events and audit references](file:///home/codespace/zeta-next-tests-20261203/200k-retrieval-6c2e3a59f4a94382990e2b17afa7c23b/governed-throughput-probe/events.jsonl)
are preserved separately from the five-run experiment.
SHA-256 of that events file:
`fcfb7fc021429551a93ca3736d98dd3d368186dc55f4aea0efc3216728f24767`.
The Zeta, Recall, and System-Stability native event-log hashes respectively
are `420b6e60fd5106290bbe9f427f64d0e6e5a78d1163de2d8e1ce170b86c7442fc`,
`f4b457fbc6a4a2f9d137bee133ee3e53272d4ce977c0780aa95adb8929eb37e7`,
and `ca4f5450052ee1449656bd5bd0d982cc51f83761edb7d4a2eb599989bf25be9a`.

## Five independent 200K retrieval runs

**Status: BLOCKED before launch, 0/5 runs completed.** The current prerequisites
do not meet the requested protocol:

- The runner uses a fixed fact seed and queries facts in their existing order.
  It does not provide the five independently seeded, non-overlapping fact and
  position sets or randomized query order required for these runs.
- The 200K inference loop does not obtain MathMesh admission and settlement
  for each block, or schedule blocks against the unchanged 40,000-token
  rolling window. The full-context reservation was denied, as required by the
  6,000-token limit.
- An independent live, admission-only probe confirmed that the unchanged
  MathMesh policy allows three consecutive identical actions, then denies the
  fourth within the 60-second window. With the current maximum 175-token
  blocks, one agent and action, and prefill wall time including those waits,
  even the theoretical minimum of 1,143 blocks requires at least 22,800
  seconds: at most 8.77 tokens/sec, below the 141.9463-token/sec target.
  Additional checkpoint splits or work would only add time. This is a
  calculated bound for the existing block configuration, not a measured
  benchmark or a claim about a different, validated block configuration.
- The existing RAG checks use supplied short-context evidence; they do not
  establish retrieval and citation verification across the complete 200K
  stored stream. Separate classifications for all requested answer and
  citation failure categories have not been established for the new protocol.
- On 2026-12-03 the persistent main filesystem had 1,632,952,320 bytes free.
  The prior optimized evidence occupied 1,129,190,848 bytes; five similarly
  sized sets would need roughly 5.65 GB, before safety headroom or backups.
  This is an estimate, not a measured requirement for the new protocol.
  `/tmp` has additional space but is temporary and is not a durable backup.

The prior short-control successes are not these five runs. No new run has
produced performance, retrieval, raw-evidence, individual-report, or SHA-256
index results. Do not mark a run passed until its required evidence exists.

[MathMesh repeat-policy probe](file:///home/codespace/zeta-next-tests-20261203/200k-retrieval-6c2e3a59f4a94382990e2b17afa7c23b/mathmesh-repeat-policy-probe.json)
contains no inference results; no policy was changed.

| Test | Status | Experiment ID | Results and evidence |
|---|---|---|---|
| 1 | Not run | Pending | Pending |
| 2 | Not run | Pending | Pending |
| 3 | Not run | Pending | Pending |
| 4 | Not run | Pending | Pending |
| 5 | Not run | Pending | Pending |

## Preparation update

The existing Zeta runner now accepts an opt-in `--checkpoint-interval` in
tokens; the default remains 2,048 and requested-stage checkpoints are still
saved. The interval is recorded in experiment events and resource results.
The focused runner, adapter, and provenance tests passed (45 tests), as did
Ruff. No historical checkpoint or evidence was removed.

In the preserved optimized checkpoint directory, 98 checkpoints each measured
10,492,696 bytes. With a 25,000-token interval, the existing 200K stage
schedule would create 13 checkpoints per run: five sets at that observed
size would occupy 682,025,240 bytes. This is a checkpoint-only planning
calculation, not a measured total for the new protocol. Other raw evidence,
RAG indexes, audit records, temporary writes, and safety headroom are not
included. Available space during the check was 1,628,057,600 bytes; capacity
for the complete integrated evidence remains unverified. Reducing the
checkpoint frequency increases potential lost progress after an interruption.
The larger writable Codespaces internal shared mount is not treated as durable
private storage because those properties have not been established.

The checked MathMesh worktree remains at `ac63088`. The Zeta streaming loop
still calls the model directly, without per-block MathMesh admission and
settlement or window-aware scheduling. MathMesh's ledger supports reported
usage, but the existing Zeta bridge settles using text estimates. The RAG
service's `/readyz` returned HTTP 200, but that endpoint checks only its
database and audit chain. Its full RAG path requires local Chroma/Ollama
dependencies and an Ollama backend; at this check those Python dependencies
were absent from the original service environment and the local Ollama API
was not listening. See the later dependency update below. Full-stream indexing
and citation verification have not been demonstrated. The runner also still
needs independent fact and position generation and randomized queries. These
are blockers, not completed runs.

## RAG dependency installation update

The RAG repository's pinned Python requirements were installed in an isolated
Python 3.13 environment under `/tmp/zeta-rag-dependencies-20261203/venv313`;
`pip check` passed. Chroma's unconstrained PostHog dependency initially produced
an API-signature error, so the isolated environment uses PostHog 3.25.0.
The pinned Zeta model environment was not changed. Ollama 0.40.19 was installed
from an official release verified against its published SHA-256, and the
configured `nomic-embed-text` embedding model was installed locally.

An isolated Ollama backend is listening on `127.0.0.1:11434`, and a separate
RAG instance using the new environment is healthy at `127.0.0.1:38001`.
The original RAG instance at port 38000 was not replaced and still uses its
original environment. The isolated instance ingested and retrieved synthetic
documents using Chroma and the local embedding model; Chroma telemetry was
disabled. Ten RAG API regression tests passed. These are not full-stream
retrieval, citation, or benchmark tests.

The isolated runtime, embedding model, service database, and operator key are
on `/tmp`, which is temporary and unsuitable as durable experiment evidence.
The RAG generation path has not been configured or verified with the pinned
SmolLM2 revision; no different generation model was downloaded or substituted.
The 200K runner still needs the required per-block governance, independent
test generation, full-stream RAG integration, and durable evidence storage.
