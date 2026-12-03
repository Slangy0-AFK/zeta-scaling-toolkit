# Zeta integration test — 2026-12-03

The pinned SmolLM2 model processed 384 tokens in three blocks, each intercepted
by the new per-forward MathMesh gate. The three-block wall time was 4.2923 s
(89.46 input tokens/s); 2.3498 s was spent in model forwards. This short burst
is not a 200K throughput measurement.

Zeta emitted three block events. It did not process the separately indexed
200K source in this test. The optional runner RAG client subsequently passed
4/4 extractive lookups and citations on a separate independently generated
200K stored source; this did not run the model over that source. The five 200K
runs have not started; a full 200K model/RAG execution, full event coverage,
governed checkpoint recovery and durable storage capacity remain unverified.
The runner refuses 200K execution until the missing integration is completed.

Private evidence: `/home/codespace/zeta-next-tests-20261203/updated-integration-20261203T1718Z`.
`zeta-events.jsonl` SHA-256:
`eb8563fefa859d78cbb82b514f01f177c9eee956f2b07c2d3c1a09d288669365`.
