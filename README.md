# Zeta Scaling Toolkit

PyTorch utilities for attention, learning-rate schedules, coordinates, and
linear initialization, with an in-process adapter for the AI Reliability &
Operations Framework. The linked tests and benchmark reports describe the
verified numerical behavior and measured workloads.

## 200K experiment evidence

The preserved historical 200K processing result was 156.3656 tokens/s
(16.5237x the 9.4631 tokens/s baseline), but model retrieval was 0/3 and
individual forwards were not MathMesh-governed. It is not a governed retrieval
result. The requested fully governed 200K run has not started.

A separate 200K stored-source RAG control returned 5/5 exact extractive answers
and citations without running the model across the stream. A five-system
production-runner recovery control processed 512 tokens, resumed after a
settled checkpoint, and returned 3/3 exact extractive answers and citations.
It used test-only overrides for correctness gates and model evaluation. A
subsequent correctness control was interrupted before completion.
The focused Zeta integration, recovery, RAG-client and storage suite passed
63 tests on 2026-12-03.

See the [experiment series results](./research/200k-blockwise-15x-20261203/SERIES_RESULTS.md)
and [runner documentation](./research/context-100k-experiment-v2/README.md)
for measurements, preservation details, and remaining launch guards.

## Components

- **`NonCollapsingAttention`** computes `softmax(tau * cos(q, k)) @ v`, where
  `tau` is learnable, starts at `tau0` (default 10), and is bounded to `[tau_min, tau_max]`
  (defaults 1 and 50) using a logit-sigmoid parameterization. This parameterization
  ensures non-zero gradients throughout the bounded range, allowing the temperature
  parameter to recover if perturbed beyond the bounds. Its normalization and softmax
  calculations use at least float32, and the result is cast to `v.dtype`. Boolean
  masks use `True` to retain a position; floating masks are added to the logits.
  Fully masked query rows return zeros. Shapes, dtypes, devices, and optional
  finite-value checks are validated; an empty key sequence raises `ValueError`,
  while empty query sequences and batches are supported. See [attention property tests](./tests/test_properties.py),
  [edge-case tests](./tests/test_edge_cases.py), and
  [regression tests](./tests/test_hardening_regressions.py).
- **`GroupedQueryAttention`** is a separate scaled-dot-product API for Q/K/V
  tensors laid out as `[batch, heads, sequence, head_dim]`. Its defaults match
  SmolLM2-360M's 15 query heads, 5 KV heads, and 64-dimensional heads. It uses
  contiguous 3:1 query-to-KV grouping, raw QK scores scaled by
  `1 / sqrt(head_dim)`, and causal masking by default; output heads are merged
  to `[batch, query_length, 960]`. For cached suffixes, query positions are
  aligned to the end of the key sequence. The grouped contractions avoid
  explicit KV expansion and use standard PyTorch contractions. The API accepts
  pre-projected Q/K/V tensors and returns merged heads; position encodings,
  caching, and output projections are composed separately.
- **`AsymptoticLRScheduler`** is the retained public class name for a schedule
  that linearly warms up, follows cosine decay to `floor_ratio * base_lr`, then
  stays at that floor. `floor_ratio` must be in `[0, 1]`, `total_steps >= 1`,
  and `0 <= warmup_steps < total_steps`. Without warmup it is mathematically
  equivalent to `CosineAnnealingLR` with the same floor inside the configured
  horizon, up to floating-point rounding; unlike stock cosine it stays clamped
  to the floor beyond that horizon. See
  [scheduler property and resume tests](./tests/test_properties.py).
- **`get_isotropic_coords`** returns pixel-centred `(x, y)` coordinates
  normalized by `max(height, width)`. **`get_scale_invariant_vit_coords`**
  returns `(radius, angle)` or, with `smooth_angle=True`,
  `(radius, cos(angle), sin(angle))`. See the
  [coordinate tests](./tests/test_properties.py) and
  [compatibility tests](./tests/test_zeta_toolkit.py).
- **`make_corrected_linear`** applies orthogonal initialization scaled by a
  gain supported by `torch.nn.init.calculate_gain`; its default is ReLU gain.
  GELU and SiLU are not supported as fixed gains. Use **`calibrate_gain`** with
  representative sample data for sequential GELU/SiLU stacks. See
  [initialization properties](./tests/test_properties.py) and
  [calibration regressions](./tests/test_hardening_regressions.py).

Deprecated `A_attn`, `T`, and `A_coords` arguments remain accepted, warn when
non-default values are supplied, and have no effect. Legacy attention
checkpoints containing `q_scale` and `k_scale` load with a warning and retain
the new module's initialized temperature; see
[compatibility tests](./tests/test_zeta_toolkit.py).

## Installation

```bash
python -m pip install zeta-scaling-toolkit
```

From a source checkout, install the package with:

```bash
python -m pip install .
```

For development and tests:

```bash
python -m pip install -e ".[dev]"
```

The latest published package version is 0.5.1. See the
[0.5.1 release notes](./RELEASE_NOTES_v0.5.1.md) and the
[0.5.2 release notes](./RELEASE_NOTES_v0.5.2.md).

## AI Reliability & Operations Framework adapter

The coordinator calls local Python integrations through
`ImportedFunctionAdapter`, which passes a mapping to the configured function
and requires a mapping result. Install Zeta in the same Python environment as
the coordinator:

```bash
python -m pip install zeta-scaling-toolkit
```

The central framework's `ImportedFunctionAdapter` calls its function with
`trace_id`, `request`, and `context`. Configure `ZETA_FUNCTION` to the adapter
that translates this coordinator payload into Zeta's shared module envelope:

```text
zeta_scaling_toolkit.adapter:handle_framework_request
```

The coordinator's current default order is MathMesh, Recall,
Deterministic RAG, Zeta, then System Stability. Its runtime passes the
original request and outputs from earlier steps as context;
`handle_framework_request` maps that callable payload to Zeta's module
envelope. Zeta reads the request without mutating the request or context;
`context.timeout_seconds` may set a lower execution budget.

`handle_request` is also available for callers that already supply the
`trace_id`, `module`, `input`, and `context` module envelope directly.

| Module | Coordinator connection | Deployment requirement |
|---|---|---|
| MathMesh | Authenticated HTTP (`MATHMESH_URL`, `MATHMESH_TOKEN`) | Deploy the compatibility route and set the URL to `/api/compat`; it requires an administrator bearer token and invokes the native model-spending path. |
| Recall | Authenticated HTTP (`RECALL_URL`, `RECALL_TOKEN`) | No production persistent-memory API or service was present in the inspected repository; the full pipeline remains blocked pending one. |
| Deterministic RAG | Authenticated HTTP (`DETERMINISTIC_RAG_URL`, `DETERMINISTIC_RAG_TOKEN`) | Deploy `/compat` with its operator bearer token; it evaluates caller-supplied answers and evidence through `/govern`, not model generation. |
| Zeta | Imported Python function (`ZETA_FUNCTION`) | Install this package and use the import target above. |
| System Stability | Imported Python function (`SYSTEM_STABILITY_FUNCTION`) | Add the System Stability source checkout to the coordinator's Python path and use `stability_framework:handle_framework_request`; recommendations are advisory. |

These are the coordinator's configured adapter types, not evidence that the
full pipeline has been exercised. The HTTP compatibility routes must be
deployed, Python component source trees must be importable, and endpoints and
credentials must be configured and validated before claiming a live
six-repository run.

The Zeta adapter currently supports `non_collapsing_attention` and
`grouped_query_attention`; inputs are in-process PyTorch tensors, not JSON
arrays:

| Field | Schema |
|---|---|
| `trace_id` | Required, non-empty string; returned unchanged in the response. |
| `module` | Required string with value `"zeta"`. |
| `input` | Required mapping. `operation` selects an operation. Both operations require floating-point `query`, `key`, and `value` tensors. |
| `context` | Required mapping from the coordinator. Additional values are accepted without mutation; optional `timeout_seconds` sets a lower execution budget. |

`non_collapsing_attention` accepts query/key/value tensors with rank at least
two, optional `attn_mask`, and optional constructor `parameters` (`tau0`,
`tau_min`, `tau_max`, `check_finite`, `length_scaling`, `train_length`, and
`tau_eff_max`). `grouped_query_attention` expects rank-four
`[batch, heads, sequence, head_dim]` tensors and accepts optional boolean
`is_causal`. The successful response schema is
`{trace_id, module: "zeta", status: "success", result: {operation, output},
error: null}`. `output` is the PyTorch tensor returned by the existing Zeta
operation.

```python
import torch
from zeta_scaling_toolkit.adapter import handle_request

response = handle_request(
    {
        "trace_id": "request-001",
        "module": "zeta",
        "input": {
            "operation": "non_collapsing_attention",
            "query": torch.randn(1, 2, 4),
            "key": torch.randn(1, 3, 4),
            "value": torch.randn(1, 3, 4),
        },
        "context": {},
    }
)
assert response["trace_id"] == "request-001"
assert response["status"] == "success"
output = response["result"]["output"]
```

Responses have `trace_id`, `module`, `status`, `result`, and `error` fields.
Successful outputs contain the operation name and original PyTorch result
tensor. Invalid requests, operation failures, and timeouts raise
`ZetaAdapterError`; its `as_response()` method gives the same fields with
`status="error"`, `result=None`, and an error code/message. Exceptions are
raised so the coordinator records the integration as failed rather than
successful. A failure response has this shape:

```python
{
    "trace_id": "request-001",
    "module": "zeta",
    "status": "error",
    "result": None,
    "error": {"code": "invalid_input", "message": "..."},
}
```

The optional `ZETA_ADAPTER_TIMEOUT_SECONDS` environment setting configures a
positive finite execution budget (default 30 seconds). A request may set
`context.timeout_seconds` to a lower budget, never a higher one. Since
operations are synchronous and in-process, hard cancellation requires
process-level supervision; over-budget results are discarded after the
operation returns. The adapter uses the standard Python logger named
`zeta_scaling_toolkit.adapter`; applications configure handlers and levels.

Run the focused adapter and existing attention API checks with:

```bash
python -m pytest -q tests/test_adapter.py tests/test_zeta_toolkit.py tests/test_grouped_query_attention.py
```

The adapter is optional: Zeta can also be used independently through the
package's public attention, scheduler, coordinate, initialization,
checkpoint, and provenance APIs.

## Quick start

```python
import torch
from zeta_scaling_toolkit import (
    AsymptoticLRScheduler,
    GroupedQueryAttention,
    NonCollapsingAttention,
    get_isotropic_coords,
    make_corrected_linear,
)

attention = NonCollapsingAttention(d_k=64)
q, k, v = (torch.randn(2, 128, 64) for _ in range(3))
# On another device, move the module too: attention = attention.to(q.device)
output = attention(q, k, v)

gqa = GroupedQueryAttention()
q = torch.randn(2, 15, 128, 64)
k = torch.randn(2, 5, 128, 64)
v = torch.randn(2, 5, 128, 64)
gqa_output = gqa(q, k, v)  # [2, 128, 960]

linear = make_corrected_linear(1024, 4096, nonlinearity="relu")
optimizer = torch.optim.Adam(linear.parameters(), lr=1e-3)
scheduler = AsymptoticLRScheduler(optimizer, total_steps=300, warmup_steps=10)

coords = get_isotropic_coords(height=224, width=448)
```

## Testing and quality checks

`pytest` runs the full deterministic property and regression suite. Coverage can
be checked with:

```bash
pytest --cov=zeta_scaling_toolkit --cov-report=term-missing --cov-fail-under=95
ruff check zeta_scaling_toolkit tests
mypy --strict zeta_scaling_toolkit
```

Run the optional mutation check with `python tools/mutation_check.py`. It
temporarily injects targeted source changes and runs the full test suite for
each one, restoring the source afterward. `KILLED` means a test detected the
injected bug; `SURVIVED` means the suite missed it. This expensive check is not
part of the default CI matrix.

CI runs the CPU test matrix and a nightly Hypothesis profile. CUDA coverage is
skipped when no CUDA device is available. See [TESTING.md](./TESTING.md).
The toolkit includes CUDA-compatible operations and an optional CUDA smoke
test, but CUDA behavior is only covered when that test runs on a CUDA-enabled
host. The Stage 1 context-ability benchmark in
[benchmarks/RESULTS.md](./benchmarks/RESULTS.md) was run on CPU; its GPU
execution and performance have not been validated.
Reviewers can see the passing full GitHub Actions matrix at commit
[719bfb7](https://github.com/Slangy0-AFK/zeta-scaling-toolkit/commit/719bfb73f97e350087cfefa9617f94571a9d02d1).

## Real-task evaluation

The matched-seed char-level language-model benchmark and its results are
documented in [benchmarks/RESULTS.md](./benchmarks/RESULTS.md). The 100-step
table is early-optimisation only. At 500 steps, only the scheduler-only variant
improved loss on all ten matched seeds; attention-only, initialization-only,
and the combined variant had higher loss. At 1,000 steps over 20 seeds, the
scheduler-only variant improved loss on all 20 matched seeds; attention-only
was worse, while initialization-only and all-components paired intervals
included zero. These results apply to the measured model and dataset only.

## Long-stream engineering run

A separate CPU FP32 experiment processed 100,000 contiguous tokens with
SmolLM2-360M-Instruct, using a bounded 64-sink plus 64-recent KV cache. The
runner exited successfully at position 99,999; 56/56 checkpoints and their
provenance/cache state were verified. Throughput was 10.7199 tokens/second,
total runtime was 9,636.7 seconds, and peak process RSS was 3,400.3 MiB.
MathMesh delivered 56/56 telemetry records with no recorded failures or drops;
the Stability observer recorded 56 advisory recommendations. These measurements describe operation for this configuration. Retrieval
outcomes and model-quality evidence are reported separately above. The
completed run used one model/configuration, and the final checkpoint was not
recovered after a physical service outage.

See the [completed run report](./research/zeta100k-fresh-20261117-5bc2985bbe99/FINAL_REPORT.md),
[provenance](./research/zeta100k-fresh-20261117-5bc2985bbe99/PROVENANCE.md), and
[research evidence checklist](./ZETA_RESEARCH_EVIDENCE_CHECKLIST.md) for
measurements and limitations. This is separate from the char-level training
benchmark above.

## Retrieval diagnostics

The original 100K retrieval result was 0/8 and has been audited from saved
evidence; it was not rerun. Two separate short diagnostics returned 0/3 at
8,192 tokens and 0/4 at 16,384 tokens. Their direct positive controls passed
(3/3 and 4/4), as did both negative controls. Each queried fact was absent
from the bounded cache after its question was prefetched. Eviction correlates
with the misses, but these tests do not establish causation or rule out model
and prompt limitations. These retrieval results are distinct from contiguous
stream processing, checkpoint/numerical integrity, and observer delivery;
they are not failures of MathMesh or evidence that the processing pipeline
failed.

See the [full short-retrieval report](./ZETA_FINAL_SHORT_RETRIEVAL_DIAGNOSTICS.md)
and [machine-readable results](./ZETA_FINAL_SHORT_RETRIEVAL_DIAGNOSTICS.json).

## 100K Experiment Integrity and Retrieval Diagnostic History

### Objective

Preserve the provenance of the completed 100K-token experiment and make clear
that its processing results and later retrieval evaluations are separate
evidence. They measure different outcomes and must not be presented as one
combined benchmark.

### Original 100K experiment preservation

The completed original evidence run processed 100,000 contiguous tokens and
passed 56/56 integrity checkpoints. Its final results were audited against
saved experiment evidence. Preserve the original logs, checkpoints, hashes,
provenance, and result files unchanged: do not rerun, overwrite, regenerate,
or modify the original experiment or its checkpoint evidence.

### Retrieval result provenance

The original 100K retrieval result (0/8 exact matches) was audited from
existing saved evidence; it was not generated by rerunning the original
100K experiment. The audit is distinct from a fresh inference reproduction.
The later retrieval diagnostics were separate experiments:

| Experiment | Result | Provenance |
|---|---|---|
| Original 100K contiguous processing | 100,000 contiguous tokens processed; 56/56 integrity checkpoints passed. | Completed preserved evidence run; final results audited from saved evidence. |
| Original 100K retrieval evaluation | 0/8 exact matches; 8/8 positive controls. | Audited from existing saved prompts, outputs, scoring, and cache-position records; no inference rerun. |
| 8,192-token retrieval diagnostic | 0/3 exact matches; 3/3 positive controls; negative control passed. | Separate diagnostic with new model and cache instances. |
| 16,384-token retrieval diagnostic | 0/4 exact matches; 4/4 positive controls; negative control passed. | Separate diagnostic with new model and cache instances. |

Neither short diagnostic replaced, modified, resumed, or reran the original
100K experiment. Keep each result attributed to its own experiment; do not
combine the 8,192- or 16,384-token diagnostic results with the original 100K
processing results.

### Interpretation and evidence

Processing 100,000 contiguous tokens and passing checkpoint integrity checks
records contiguous-token processing and checkpoint integrity. Simultaneous
context retention and long-range retrieval are separate evaluation dimensions.
The retrieval misses do not invalidate the processing run; available diagnostic
evidence has not identified their cause.

See the [completed run report](./research/zeta100k-fresh-20261117-5bc2985bbe99/FINAL_REPORT.md)
and [provenance](./research/zeta100k-fresh-20261117-5bc2985bbe99/PROVENANCE.md),
as well as the [retrieval diagnostics report](./ZETA_FINAL_SHORT_RETRIEVAL_DIAGNOSTICS.md)
and [machine-readable results](./ZETA_FINAL_SHORT_RETRIEVAL_DIAGNOSTICS.json).

## Runtime and evaluation characteristics

- Opt-in log-length temperature scaling compensates for softmax dilution as
  unmasked key count grows. The synthetic measurement and approximation are
  recorded in [benchmarks/RESULTS.md](./benchmarks/RESULTS.md) and tested in
  [test_properties.py](./tests/test_properties.py). For floating masks, every finite bias counts
  as visible, including large negative padding sentinels. Pass a boolean
  `visibility_mask` alongside the additive `attn_mask` to exclude padding while
  retaining finite biases; the two masks are intersected.
- RoPE and ALiBi use relative-position terms rather than learned absolute
  position tables. Their
  relative-position and numerical properties are covered in
  [test_properties.py](./tests/test_properties.py); extrapolation quality is
  task-dependent and must be measured.
- The optional streaming mask exposes a fixed window plus sink tokens; each
  query attends only to visible keys. Its
  visibility set is tested in [test_properties.py](./tests/test_properties.py).
  The mask alone is dense. `StreamingKVCache` supplies a bounded inference-only
  KV cache when used one token at a time; it detaches cached values and retains
  only sinks plus a recent window. Cache retention and agreement with the dense
  mask are tested in [test_properties.py](./tests/test_properties.py).
- Attention uses SDPA when one scale applies to every row and chunks query rows
  for row-specific scales or fully masked rows. Dense masks and ALiBi biases
  still use quadratic memory when constructed for a full sequence.
  `forward_streaming` bounds per-chunk forward work; saved autograd activations
  grow with query length. Some CPU inputs process up to 16 chunks at once. For
  ALiBi, its default assumes the last broadcast batch
  dimension is heads when there are at least two batch dimensions; set
  `head_axis` explicitly for other layouts, e.g. `head_axis=0` for `(H, Q, D)`.
  The matched-context attention timings and perplexity measurements are in
  [benchmarks/RESULTS.md](./benchmarks/RESULTS.md#windowed-attention-versus-full-causal-attention).
  The context-use experiments and their negative result are summarized in
  [docs/REPORT.md](./docs/REPORT.md).
- RoPE angles are computed in float64 from int64 positions before casting back
  to the input type. Large positions should not be converted directly to
  float16 or bfloat16; the precision behavior is tested in
  [test_properties.py](./tests/test_properties.py). Create position tensors as
  int64 before conversion to avoid irreversible rounding.
- Language-model measurements use one 32-wide model and one small dataset; the
  synthetic vision task used 500 steps. Their measurement scope is documented
  in
  [benchmarks/RESULTS.md](./benchmarks/RESULTS.md).

## API behavior and operating considerations

- The epsilon in normalization makes scale invariance approximate near zero;
  its relative effect becomes small for vector norms around `1e-2` and larger.
  Without additive biases, zero queries produce uniform weights over visible
  keys, not necessarily zero output; small query/key norms can make attention
  much less selective.
- Move attention modules and inputs to the same device with `.to(device)`;
  the learnable temperature is a module parameter and is not moved automatically.
- Attention temperature is bounded to `[tau_min, tau_max]` via a logit-sigmoid
  parameterization; at extreme raw_tau values, sigmoid saturation may produce zero
  gradients, but the parameter can recover for finite perturbations.
- Configure attention temperatures with `tau_min < tau_max`.
- Use data-dependent `calibrate_gain` for GELU/SiLU initialization.
- An all-masked attention row returns a zero vector.
- The `(cos(angle), sin(angle))` representation removes the branch cut away
  from the origin; angle remains undefined at the origin.
- For rectangular orthogonal matrices with fewer output than input features,
  norm shrinkage of roughly `sqrt(out_features / in_features)` is structurally
  expected. See [initialization properties](./tests/test_properties.py).
- `calibrate_gain` equalises the whole-batch norm, not each sample's norm. For
  GELU/SiLU in deep stacks without normalisation layers the batch norm can be
  preserved while the median sample's signal collapses (the fixed-seed
  30-layer SiLU characterization test checks for a median per-row ratio below
  0.5). See `test_known_limitation_silu_calibration_*`.
  Check per-sample output-to-input norm ratios on representative held-out data,
  and consider normalization layers if individual signals collapse.
- `calibrate_gain` emits a `RuntimeWarning` when its target ratio is not reached
  within 2% (for example, bounded activations such as tanh may not reach 1.0);
  it retains the best-effort parameters when emitting this warning.
- `calibrate_gain` is now transactional: if validation fails on any layer, all
  parameters revert to their original values.
- To resume the scheduler, restore optimizer and scheduler state dicts. If using
  `last_epoch >= 0` directly, each optimizer group must contain its original
  `initial_lr`; restore the original value rather than the current decayed LR.

## License and support

Python >= 3.9 and PyTorch >= 2.0. MIT License; see [LICENSE](./LICENSE).
Evaluate the documented measurements against the intended model, data, and
training budget before deployment.
