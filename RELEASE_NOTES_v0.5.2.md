# Release notes: zeta-scaling-toolkit 0.5.2

## Summary

Version 0.5.2 adds a local Python adapter for the AI Reliability & Operations
Framework. Existing Zeta operations and their numerical behavior are
unchanged.

## Changes

- Add `zeta_scaling_toolkit.adapter:handle_request` for the shared
  `trace_id`, `module`, `input`, and `context` envelope.
- Add `zeta_scaling_toolkit.adapter:handle_framework_request` for the central
  framework's imported-function payload (`trace_id`, `request`, `context`).
- Export `ZetaAdapter`, `ZetaAdapterError`, `handle_request`, and
  `handle_framework_request` from the package root.
- Support `non_collapsing_attention` and `grouped_query_attention` requests,
  returning the original PyTorch output tensor in a consistent response.
- Validate the request envelope and operation inputs, preserve trace IDs, and
  surface invalid input, execution, configuration, and timeout errors.
- Configure the default execution budget with
  `ZETA_ADAPTER_TIMEOUT_SECONDS` (default: 30 seconds); a per-request
  `context.timeout_seconds` may lower but not raise that configured maximum.
- Update the README with installation, framework setup, request/response
  examples, integration checks, and independent-use instructions.

## Compatibility

- Python support remains `>=3.9`.
- Runtime dependencies remain `torch>=2.0.0`; no new service or paid
  dependency is introduced.
- The adapter uses the existing in-process package API and does not change
  existing attention, scheduling, initialization, or checkpoint behavior.
- Build metadata uses an SPDX license expression and setuptools 77.0.1 or
  newer; that build backend still supports Python 3.9.

## Timeout behavior

The adapter measures synchronous operation duration and rejects results that
exceed the configured budget. Python cannot safely interrupt an already
running in-process PyTorch kernel; deployments requiring hard cancellation
must enforce it in a process supervisor.
