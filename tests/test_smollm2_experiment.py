"""Resume behavior tests for the isolated SmolLM2 experiment runner."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/context-100k-experiment-v2"))
import run_experiment  # noqa: E402

has_completed_results = run_experiment.has_completed_results


def test_fact_seed_changes_answers_and_remains_reproducible(monkeypatch):
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", (128, 50_000, 99_000))
    monkeypatch.setattr(
        run_experiment, "backend_encode", lambda _tokenizer, text: SimpleNamespace(ids=list(text))
    )
    first = run_experiment.generate_facts(None, seed=10)
    assert first == run_experiment.generate_facts(None, seed=10)
    second = run_experiment.generate_facts(None, seed=11)
    assert {fact["identifier"] for fact in first}.isdisjoint(
        fact["identifier"] for fact in second
    )
    assert {fact["value"] for fact in first}.isdisjoint(fact["value"] for fact in second)


@pytest.mark.parametrize(
    ("status", "expected"),
    [("completed", True), ("incomplete", False), ("failed", False)],
)
def test_resume_only_short_circuits_completed_results(tmp_path, status, expected):
    results_path = tmp_path / "resource-results.json"
    results_path.write_text(json.dumps({"status": status}), encoding="utf-8")

    assert has_completed_results(results_path) is expected


def test_resume_rejects_invalid_existing_result_status(tmp_path):
    results_path = tmp_path / "resource-results.json"
    results_path.write_text(json.dumps({"status": "running"}), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid status"):
        has_completed_results(results_path)


def test_completed_governed_result_requires_verified_evidence_index(tmp_path):
    from governed_recovery import write_evidence_index

    results = tmp_path / "resource-results.json"
    results.write_text(json.dumps({"status": "completed", "evidence_index_required": True}))
    assert not has_completed_results(results)
    write_evidence_index(tmp_path)
    assert has_completed_results(results)
    results.write_text(json.dumps({"status": "completed", "evidence_index_required": True, "changed": 1}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        has_completed_results(results)


def test_configure_experiment_supports_200k_and_explicit_fact_positions(monkeypatch):
    monkeypatch.setattr(run_experiment, "STAGES", run_experiment.DEFAULT_STAGES)
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", run_experiment.DEFAULT_FACT_POSITIONS)
    monkeypatch.setattr(run_experiment, "MAX_POSITIONS", 100_512)

    run_experiment.configure_experiment(200_000, [128, 100_000, 199_000])

    assert run_experiment.STAGES[-1] == 200_000
    assert run_experiment.FACT_POSITIONS == (128, 100_000, 199_000)
    assert run_experiment.MAX_POSITIONS == 200_512
    assert run_experiment.STAGES == (*run_experiment.DEFAULT_STAGES, 200_000)
    assert {50_000, 100_000, 150_000, 200_000}.issubset(run_experiment.STAGES)


@pytest.mark.parametrize(
    ("target_tokens", "fact_positions", "message"),
    [
        (65_538, [128], "at least 65539"),
        (200_000, [], "nonempty"),
        (200_000, [128, 128], "strictly increasing"),
        (200_000, [199_999, 200_000], "within the target"),
    ],
)
def test_configure_experiment_rejects_invalid_targets_and_facts(
    monkeypatch, target_tokens, fact_positions, message
):
    monkeypatch.setattr(run_experiment, "STAGES", run_experiment.DEFAULT_STAGES)
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", run_experiment.DEFAULT_FACT_POSITIONS)
    monkeypatch.setattr(run_experiment, "MAX_POSITIONS", 100_512)

    with pytest.raises(ValueError, match=message):
        run_experiment.configure_experiment(target_tokens, fact_positions)


def test_governance_segments_are_contiguous_bounded_and_report_partial_progress():
    segments = run_experiment.governance_segment_records(200_000, 6_100)

    assert len(segments) == 34
    assert segments[0]["status"] == "completed"
    assert segments[1]["processed_tokens"] == 100
    assert segments[1]["status"] == "partial"
    assert segments[2]["status"] == "not_started"
    assert segments[-1]["end_position_exclusive"] == 200_000
    assert segments[-1]["tokens"] == 2_000
    assert all(0 < segment["tokens"] <= 6_000 for segment in segments)
    assert all(
        left["end_position_exclusive"] == right["start_position"]
        for left, right in zip(segments, segments[1:])
    )


def test_periodic_checkpoint_schedule_resumes_after_last_saved_position():
    assert run_experiment.next_periodic_checkpoint(12_000, 25_000) == 25_000
    assert run_experiment.next_periodic_checkpoint(25_000, 25_000) == 50_000
    assert run_experiment.next_periodic_checkpoint(26_000, 25_000) == 50_000
    with pytest.raises(ValueError, match="interval"):
        run_experiment.next_periodic_checkpoint(0, 0)


def test_output_lock_excludes_another_process_and_is_released(tmp_path):
    child = (
        "import fcntl,sys\n"
        "with open(sys.argv[1], 'r+') as lock:\n"
        "    try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    except BlockingIOError: sys.exit(7)\n"
    )
    with run_experiment.lock_output_directory(tmp_path):
        result = subprocess.run(
            [sys.executable, "-c", child, str(tmp_path / ".runner.lock")], timeout=10, check=False
        )
        assert result.returncode == 7
        with pytest.raises(RuntimeError, match="another runner"):
            with run_experiment.lock_output_directory(tmp_path):
                pytest.fail("second runner acquired the lock")
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path / ".runner.lock")], timeout=10, check=False
    )
    assert result.returncode == 0


def test_runner_rejects_nonpositive_checkpoint_interval_before_creating_output(monkeypatch, tmp_path):
    output = tmp_path / "output"
    monkeypatch.setattr(run_experiment, "STAGES", run_experiment.STAGES)
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", run_experiment.FACT_POSITIONS)
    monkeypatch.setattr(run_experiment, "MAX_POSITIONS", run_experiment.MAX_POSITIONS)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment.py",
            "--snapshot",
            str(tmp_path / "snapshot"),
            "--output-dir",
            str(output),
            "--checkpoint-interval",
            "0",
        ],
    )
    with pytest.raises(ValueError, match="checkpoint interval"):
        run_experiment.main()
    assert not output.exists()


def test_200k_runner_rejects_missing_governance_before_creating_output(monkeypatch, tmp_path):
    output = tmp_path / "output"
    monkeypatch.setattr(run_experiment, "STAGES", run_experiment.STAGES)
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", run_experiment.FACT_POSITIONS)
    monkeypatch.setattr(run_experiment, "MAX_POSITIONS", run_experiment.MAX_POSITIONS)
    monkeypatch.setattr(
        sys, "argv",
        ["run_experiment.py", "--snapshot", str(tmp_path), "--output-dir", str(output),
         "--target-tokens", "200000"],
    )
    with pytest.raises(ValueError, match="requires per-forward MathMesh governance"):
        run_experiment.main()
    assert not output.exists()


def test_larger_blocks_are_opt_in_and_still_require_governance(monkeypatch, tmp_path):
    output = tmp_path / "output"
    monkeypatch.setattr(run_experiment, "STAGES", run_experiment.STAGES)
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", run_experiment.FACT_POSITIONS)
    monkeypatch.setattr(run_experiment, "MAX_POSITIONS", run_experiment.MAX_POSITIONS)
    arguments = [
        "run_experiment.py", "--snapshot", str(tmp_path), "--output-dir", str(output),
        "--target-tokens", "200000", "--block-size",
    ]
    monkeypatch.setattr(sys, "argv", [*arguments, "512"])
    with pytest.raises(ValueError, match="requires per-forward MathMesh governance"):
        run_experiment.main()
    monkeypatch.setattr(sys, "argv", [*arguments, "513"])
    with pytest.raises(ValueError, match="invalid runtime"):
        run_experiment.main()
    assert not output.exists()


def test_governed_resume_fails_closed_before_creating_output(monkeypatch, tmp_path):
    output = tmp_path / "output"
    monkeypatch.setattr(run_experiment, "STAGES", run_experiment.STAGES)
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", run_experiment.FACT_POSITIONS)
    monkeypatch.setattr(run_experiment, "MAX_POSITIONS", run_experiment.MAX_POSITIONS)
    monkeypatch.setattr(
        sys, "argv",
        ["run_experiment.py", "--snapshot", str(tmp_path), "--output-dir", str(output),
         "--resume", "--mathmesh-source", str(tmp_path), "--mathmesh-url", "http://localhost:33001",
         "--mathmesh-agent-id", "agent"],
    )
    with pytest.raises(ValueError, match="checkpoint recovery is not yet verified"):
        run_experiment.main()
    assert not output.exists()


def test_200k_runner_rejects_missing_full_stream_rag_integration(monkeypatch, tmp_path):
    output = tmp_path / "output"
    monkeypatch.setattr(run_experiment, "STAGES", run_experiment.STAGES)
    monkeypatch.setattr(run_experiment, "FACT_POSITIONS", run_experiment.FACT_POSITIONS)
    monkeypatch.setattr(run_experiment, "MAX_POSITIONS", run_experiment.MAX_POSITIONS)
    monkeypatch.setattr(
        sys, "argv",
        ["run_experiment.py", "--snapshot", str(tmp_path), "--output-dir", str(output),
         "--target-tokens", "200000", "--mathmesh-source", str(tmp_path),
         "--mathmesh-url", "http://localhost:33001", "--mathmesh-agent-id", "agent",
         "--recall-source", str(tmp_path), "--stability-source", str(tmp_path)],
    )
    with pytest.raises(ValueError, match="requires RAG and its isolated evidence database"):
        run_experiment.main()
    sys.argv.extend(["--rag-url", "http://localhost:33002", "--rag-db", str(tmp_path / "rag.db")])
    with pytest.raises(RuntimeError, match="blocked until full-stream RAG"):
        run_experiment.main()
    assert not output.exists()


def test_restore_rejects_checkpoint_with_another_experiment_id(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.safetensors"
    run_experiment.save_file(
        {"positions": torch.empty(0, dtype=torch.long)},
        str(checkpoint_path),
        metadata={
            "stream_sha256": "stream",
            "model_sha256": "model",
            "model_revision": run_experiment.REVISION,
            "experiment_id": "a" * 32,
        },
    )

    with pytest.raises(ValueError, match="experiment ID"):
        run_experiment.restore_checkpoint(
            object(),
            checkpoint_path,
            stream_sha256="stream",
            model_sha256="model",
            model_forward_calls=0,
            device=torch.device("cpu"),
            experiment_id="b" * 32,
            expected_sha256=run_experiment.digest(checkpoint_path),
        )


def test_restore_checks_recorded_checkpoint_hash_before_loading(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.safetensors"
    checkpoint_path.write_bytes(b"corrupted checkpoint")

    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        run_experiment.restore_checkpoint(
            object(),
            checkpoint_path,
            stream_sha256="stream",
            model_sha256="model",
            model_forward_calls=0,
            device=torch.device("cpu"),
            expected_sha256="0" * 64,
        )


def test_hashed_checkpoint_restores_blockwise_model_continuation(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    options = {"max_positions": 64, "block_size": 4, "window": 8, "sink_tokens": 2}
    original = run_experiment.BlockwiseExperimentalPositionAdapter(model, **options)
    original.forward(torch.tensor([[1, 2, 3, 4]]))
    path = tmp_path / "checkpoint.safetensors"
    run_experiment.save_checkpoint(
        original, path, stream_sha256="stream", model_sha256="model", experiment_id="run"
    )
    saved_hash = run_experiment.digest(path)
    with pytest.raises(FileExistsError):
        run_experiment.save_checkpoint(
            original, path, stream_sha256="stream", model_sha256="model",
            experiment_id="run", exclusive=True,
        )
    assert run_experiment.digest(path) == saved_hash
    restored = run_experiment.BlockwiseExperimentalPositionAdapter(model, **options)
    assert run_experiment.restore_checkpoint(
        restored, path, stream_sha256="stream", model_sha256="model",
        model_forward_calls=1, device=torch.device("cpu"), experiment_id="run",
        expected_sha256=run_experiment.digest(path),
    ) == 4
    tokens = torch.tensor([[5, 6]])
    torch.testing.assert_close(original.forward(tokens), restored.forward(tokens))


def test_native_baseline_limits_governed_context_without_changing_legacy_prefix(monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    tokenizer = SimpleNamespace(decode=lambda *_args, **_kwargs: "answer")
    fact = {"identifier": "unique", "start": 2, "end": 3, "value": "answer"}
    monkeypatch.setattr(run_experiment, "GOVERNANCE_SEGMENT_LIMIT", 280)
    monkeypatch.setattr(run_experiment, "question_suffix", lambda *_args: ([4, 5], 0))
    monkeypatch.setattr(run_experiment, "greedy_answer", lambda *_args: ([], 0.0, 0.0))
    stream = list(range(30))

    governed = run_experiment.run_native_baseline(
        model, tokenizer, stream, [fact], torch.device("cpu"), governed=True
    )[0]
    legacy = run_experiment.run_native_baseline(
        model, tokenizer, stream, [fact], torch.device("cpu")
    )[0]
    assert governed["native_prefix_tokens"] == 10
    assert governed["governed_context_limited"] is True
    assert governed["total_prompt_tokens"] + run_experiment.MAX_GENERATED_TOKENS + 256 == 280
    assert legacy["native_prefix_tokens"] == 30
    assert "governed_context_limited" not in legacy
    monkeypatch.setattr(run_experiment, "GOVERNANCE_SEGMENT_LIMIT", 270)
    with pytest.raises(ValueError, match="cannot fit"):
        run_experiment.run_native_baseline(
            model, tokenizer, stream, [fact], torch.device("cpu"), governed=True
        )


def test_512_token_block_matches_smaller_bounded_cache_blocks():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    common = {"max_positions": 2048, "window": 64, "sink_tokens": 64}
    large = run_experiment.BlockwiseExperimentalPositionAdapter(model, block_size=512, **common)
    small = run_experiment.BlockwiseExperimentalPositionAdapter(model, block_size=175, **common)
    tokens = torch.arange(512, dtype=torch.long).remainder(48)[None, :]
    large_logits = large.forward(tokens)
    small_logits = torch.cat(
        [small.forward(tokens[:, start:start + 175]) for start in range(0, 512, 175)], dim=1
    )
    torch.testing.assert_close(large_logits, small_logits, atol=2e-4, rtol=2e-4)
    for left, right in zip(large.cache.layers, small.cache.layers):
        torch.testing.assert_close(left.storage.keys, right.storage.keys, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(left.storage.values, right.storage.values, atol=2e-4, rtol=2e-4)
        assert torch.equal(left.storage.positions, right.storage.positions)


def test_zeta_block_event_records_mathmesh_block_and_reaches_consumers(monkeypatch, tmp_path):
    observed = []
    samples = []

    class Ledger:
        def __init__(self, *_):
            pass

        def ingest_system_event(self, event):
            observed.append(("system", event))

        def ingest(self, event):
            observed.append(("recall", event))

    class Monitor:
        def __init__(self, *_, **__):
            pass

        def sample(self):
            samples.append(True)

        def ingest(self, event):
            observed.append(("stability", event))

    modules = {
        "deeptrace.fact_ledger": SimpleNamespace(FactLedger=Ledger),
        "monitor": SimpleNamespace(ProcessMonitor=Monitor),
    }
    original_import = run_experiment.importlib.import_module
    monkeypatch.setattr(
        run_experiment.importlib, "import_module",
        lambda name, *args, **kwargs: (
            modules[name] if name in modules else original_import(name, *args, **kwargs)
        ),
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    governor = SimpleNamespace(consume_completed_block=lambda count: f"block-{count}")
    sink = run_experiment.build_native_event_sink(
        tmp_path, "experiment", "attempt", [], "stream", tmp_path, tmp_path,
        governor=governor,
    )
    sink("model_block_forward", {"first_position": 0, "input_tokens": 2})

    assert [name for name, _ in observed] == ["recall", "stability"]
    assert len(samples) == 2
    assert all(event["details"]["mathmesh_block"] == "block-2" for _, event in observed)
    event_path = tmp_path / "attempts/attempt/zeta/native_event_log.jsonl"
    assert json.loads(event_path.read_text())["details"]["mathmesh_block"] == "block-2"


def test_governed_checkpoint_history_requires_hash_and_matching_zeta_events(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "position-000004.safetensors"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")
    digest = run_experiment.digest(checkpoint)
    entry = {
        "experiment_id": "run", "stream_sha256": "stream", "processed_tokens": 4,
        "first_position": 0, "last_position": 3, "model_forward_calls": 1,
        "checkpoint": str(checkpoint.relative_to(tmp_path)), "checkpoint_sha256": digest,
    }
    zeta_path = tmp_path / "attempts/attempt/zeta/native_event_log.jsonl"
    zeta_path.parent.mkdir(parents=True)
    events = [
        {"operation": "model_block_forward", "experiment_id": "run",
         "details": {"first_position": 0, "last_position": 3, "input_tokens": 4,
                     "mathmesh_block": "block-1", "model_forward_calls": 1}},
        {"operation": "checkpoint_saved", "experiment_id": "run",
         "details": {"path": str(checkpoint), "sha256": digest, "next_position": 4,
                     "model_forward_calls": 1}},
    ]
    zeta_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    run_experiment.verify_checkpoint_history([entry], tmp_path, "run", "stream")
    checkpoint.write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        run_experiment.verify_checkpoint_history([entry], tmp_path, "run", "stream")
    checkpoint.write_bytes(b"checkpoint")
    zeta_path.write_text(json.dumps(events[-1]) + "\n")
    with pytest.raises(ValueError, match="matching Zeta block"):
        run_experiment.verify_checkpoint_history([entry], tmp_path, "run", "stream")
    zeta_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    recovery_path = tmp_path / "attempts/second/zeta/native_event_log.jsonl"
    recovery_path.parent.mkdir(parents=True)
    recovered = {
        "operation": "checkpoint_recovered",
        "details": {"next_position": 4, "sha256": digest, "model_forward_calls": 1},
    }
    block = {
        "operation": "model_block_forward",
        "details": {"first_position": 4, "last_position": 5, "input_tokens": 2,
                    "mathmesh_block": "block-2", "model_forward_calls": 2},
    }
    recovery_path.write_text(json.dumps(recovered) + "\n" + json.dumps(block) + "\n")
    run_experiment.verify_checkpoint_history([entry], tmp_path, "run", "stream")
    block["details"]["first_position"] = 5
    recovery_path.write_text(json.dumps(recovered) + "\n" + json.dumps(block) + "\n")
    with pytest.raises(ValueError, match="not contiguous"):
        run_experiment.verify_checkpoint_history([entry], tmp_path, "run", "stream")


def test_governed_recovery_verifies_all_attempts_and_rejects_unrecorded_blocks(
    monkeypatch, tmp_path
):
    import governed_recovery

    previous = tmp_path / "attempts/previous/zeta"
    previous.mkdir(parents=True)
    (tmp_path / "attempts/current").mkdir()
    zeta_path = previous / "native_event_log.jsonl"
    zeta_path.write_text(json.dumps({
        "operation": "model_block_forward", "details": {"mathmesh_block": "one"},
    }) + "\n")
    journal_path = tmp_path / "mathmesh-forward-events.jsonl"
    event = {
        "action_id": "previous", "phase": "forward_completed",
        "workload": "stream_prefill", "block": "one",
    }
    journal_path.write_text(json.dumps(event) + "\n")
    governor = SimpleNamespace(journal=journal_path)
    seen = []
    monkeypatch.setattr(run_experiment, "verify_checkpoint_history", lambda *args: seen.append("checkpoint"))
    monkeypatch.setattr(governed_recovery, "verify_evidence_prefixes", lambda *_args: None)
    monkeypatch.setattr(
        run_experiment, "verify_governance_evidence",
        lambda *_args: {"status": "verified"},
    )
    monkeypatch.setattr(
        run_experiment, "verify_cross_system_evidence",
        lambda _root, _experiment, action, **_kwargs: seen.append(action) or {"status": "verified"},
    )
    required = [
        "mathmesh-forward-events.jsonl", "rag-events.jsonl",
        "attempts/previous/zeta/native_event_log.jsonl",
        "attempts/previous/recall/native_event_log.jsonl",
        "attempts/previous/stability/native_event_log.jsonl",
    ]
    entries = [{
        "checkpoint": "attempts/previous/checkpoints/position-000004.safetensors",
        "evidence_prefixes": dict.fromkeys(required, {}),
    }]
    result = run_experiment.verify_governed_recovery(
        governor, tmp_path, "run", "current", entries, "stream"
    )
    assert result["status"] == "verified"
    assert seen == ["checkpoint", "previous"]
    event["block"] = "unrecorded"
    journal_path.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="lack complete Zeta"):
        run_experiment.verify_governed_recovery(
            governor, tmp_path, "run", "current", entries, "stream"
        )
    event["action_id"] = "missing-attempt"
    journal_path.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="attempt directories differ"):
        run_experiment.verify_governed_recovery(
            governor, tmp_path, "run", "current", entries, "stream"
        )


def test_governed_prefill_separates_model_and_actual_wait_time():
    zeta = [
        {"operation": "model_block_forward", "details": {
            "mathmesh_block": "one", "input_tokens": 2, "first_position": 0, "last_position": 1}},
        {"operation": "model_block_forward", "details": {
            "mathmesh_block": "two", "input_tokens": 3, "first_position": 2, "last_position": 4}},
    ]
    mathmesh = [
        {"phase": "forward_completed", "block": "one", "input_tokens": 2, "inference_seconds": 1.0},
        {"phase": "scheduled_wait", "block": "two", "session": "two", "reason": "window", "seconds": 7.0},
        {"phase": "scheduled_wait_completed", "block": "two", "session": "two", "reason": "window",
         "elapsed_seconds": 8.0},
        {"phase": "forward_completed", "block": "two", "input_tokens": 3, "inference_seconds": 1.5},
    ]
    result = run_experiment.summarize_governed_prefill(zeta, mathmesh, 5, 10.5)
    assert result["model_forward_tokens_per_second"] == 2.0
    assert result["scheduler_wait_seconds"] == 8.0
    assert result["prefill_excluding_scheduler_wait_tokens_per_second"] == 2.0
    with pytest.raises(ValueError, match="timing is incomplete"):
        run_experiment.summarize_governed_prefill(zeta, mathmesh[:-2] + mathmesh[-1:], 5, 10.5)
    zeta.append({"operation": "model_block_forward",
                 "details": {"mathmesh_block": "replay", "input_tokens": 2,
                             "first_position": 0, "last_position": 1}})
    mathmesh.append({"phase": "forward_completed", "block": "replay",
                     "input_tokens": 2, "inference_seconds": 1.0})
    with pytest.raises(ValueError, match="do not cover"):
        run_experiment.summarize_governed_prefill(zeta, mathmesh, 5, 12.0)
    resumed = run_experiment.summarize_governed_prefill(
        zeta, mathmesh, 5, 12.0, allow_replays=True
    )
    assert resumed["stream_tokens_processed_including_replays"] == 7
    assert resumed["model_forward_tokens_per_second"] == pytest.approx(5 / 3.5)
    mathmesh.extend([
        {"phase": "scheduled_wait", "block": "aborted", "session": "aborted",
         "reason": "window", "workload": "stream_prefill"},
        {"phase": "scheduled_wait_completed", "block": "aborted", "session": "aborted",
         "reason": "window", "workload": "stream_prefill", "elapsed_seconds": 2.0},
    ])
    with_aborted = run_experiment.summarize_governed_prefill(
        zeta, mathmesh, 5, 14.0, allow_replays=True
    )
    assert with_aborted["scheduler_wait_seconds"] == 10.0
    with pytest.raises(ValueError, match="timing is incomplete"):
        run_experiment.summarize_governed_prefill(
            zeta, mathmesh[:-1], 5, 14.0, allow_replays=True
        )
    mathmesh[-1]["phase"] = "scheduled_wait_interrupted"
    interrupted = run_experiment.summarize_governed_prefill(
        zeta, mathmesh, 5, 14.0, allow_replays=True
    )
    assert interrupted["scheduler_wait_seconds"] == 10.0
    for event in (zeta[0], zeta[2]):
        event["details"]["first_position"] = 1
        event["details"]["last_position"] = 2
    with pytest.raises(ValueError, match="leave a gap"):
        run_experiment.summarize_governed_prefill(zeta, mathmesh, 5, 12.0, allow_replays=True)


def test_run_clock_preserves_start_and_rejects_configuration_changes(tmp_path):
    clock = tmp_path / "clock.json"
    context = {"experiment_id": "experiment", "block_size": 512}
    started = run_experiment.time.time() - 10
    assert run_experiment.establish_run_clock(clock, context, resume=False, started_at=started) == started
    assert run_experiment.establish_run_clock(clock, context, resume=True, started_at=0) == started
    with pytest.raises(ValueError, match="configuration differs"):
        run_experiment.establish_run_clock(
            clock, {**context, "block_size": 175}, resume=True, started_at=0
        )
    with pytest.raises(FileExistsError):
        run_experiment.establish_run_clock(clock, context, resume=False, started_at=started)


def test_all_attempts_are_verified_and_unknown_attempts_are_rejected(tmp_path, monkeypatch):
    journal = tmp_path / "mathmesh-forward-events.jsonl"
    rag = tmp_path / "rag-events.jsonl"
    governor = SimpleNamespace(journal=journal)
    events = []
    for action in ("first", "second"):
        zeta = tmp_path / "attempts" / action / "zeta" / "native_event_log.jsonl"
        zeta.parent.mkdir(parents=True)
        zeta.write_text(json.dumps({
            "operation": "model_block_forward", "details": {"mathmesh_block": action},
        }) + "\n", encoding="utf-8")
        events.append({"action_id": action, "phase": "forward_completed",
                       "workload": "stream_prefill", "block": action})
    journal.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    rag.write_text(json.dumps({"action_id": "second"}) + "\n", encoding="utf-8")
    checked = []
    def verify(_output, _experiment, action, *, require_rag, require_forward_samples):
        assert require_forward_samples
        checked.append((action, require_rag))
        return {"counts": {"zeta_model_blocks": 1}}
    monkeypatch.setattr(run_experiment, "verify_cross_system_evidence", verify)
    result = run_experiment.verify_all_attempt_evidence(
        governor, tmp_path, "experiment", "second", require_rag=True
    )
    assert result["status"] == "verified"
    assert checked == [("first", False), ("second", True)]
    journal.write_text(json.dumps(events[1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="attempt directories differ"):
        run_experiment.verify_all_attempt_evidence(
            governor, tmp_path, "experiment", "second", require_rag=True
        )


def test_final_report_uses_requested_target_instead_of_100k_default(tmp_path):
    report_path = tmp_path / "FINAL_REPORT.md"

    run_experiment.write_final_report(
        report_path,
        "PARTIAL",
        199_000,
        [],
        [],
        [],
        {"requested_tokens": 200_000},
    )

    report = report_path.read_text(encoding="utf-8")
    assert "199,000 of 200,000" in report
    assert "100,000-token" not in report


def test_system_reports_record_evidence_hashes_and_rag_results(tmp_path):
    files = [
        "stream.safetensors", "progress.jsonl", "resource-results.json", "ground-truth.json",
        "mathmesh-forward-events.jsonl", "rag-events.jsonl", "rag-retrieval-results.json",
        "rag-snapshot.sqlite3", "attempts/one/zeta/native_event_log.jsonl",
        "attempts/one/checkpoints/position-000002.safetensors",
        "attempts/one/recall/native_event_log.jsonl",
        "attempts/one/stability/native_event_log.jsonl",
        "attempts/one/mathmesh-final/mathmesh-audit-snapshot.json",
        "attempts/one/rag-preflight.sqlite3",
    ]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    resources = {
        "status": "completed", "processed_tokens": 2, "governed_performance": {},
        "governance_verification": {"status": "verified"},
        "cross_system_verification": {"status": "verified"},
        "peak_rss_mib": 1.0, "rag_retrieval": {"exact_matches": 1},
    }
    run_experiment.write_system_reports(tmp_path, resources)
    reports = tmp_path / "reports"
    assert {path.name for path in reports.iterdir()} == {
        "zeta.md", "recall.md", "mathmesh.md", "system-stability.md", "deterministic-rag.md"
    }
    rag_report = (reports / "deterministic-rag.md").read_text(encoding="utf-8")
    assert '"exact_matches": 1' in rag_report
    assert run_experiment.digest(tmp_path / "rag-snapshot.sqlite3") in rag_report
    with pytest.raises(FileExistsError):
        run_experiment.write_system_reports(tmp_path, resources)


def test_exact_value_match_requires_the_answer_to_equal_the_stored_value():
    assert run_experiment.exact_value_match(" 0123456789\n", "0123456789")
    assert not run_experiment.exact_value_match("The stored value is 0123456789.", "0123456789")


def test_model_retrieval_queries_are_seeded_and_position_blind(monkeypatch):
    seen = []
    facts = [
        {"identifier": f"fact-{index}", "value": "answer", "start": index * 100,
         "end": index * 100 + 1}
        for index in range(5)
    ]
    monkeypatch.setattr(
        run_experiment, "question_suffix",
        lambda _tokenizer, question: (seen.append(question) or [1], 0),
    )
    storage = SimpleNamespace(positions=torch.tensor([0]))
    branch = SimpleNamespace(
        forward=lambda _: torch.tensor([[[1.0]]]),
        cache=SimpleNamespace(
            layers=[SimpleNamespace(storage=storage)], get_seq_length=lambda: 500,
        ),
        model_forward_calls=1,
    )
    monkeypatch.setattr(run_experiment, "clone_adapter", lambda _: branch)
    monkeypatch.setattr(
        run_experiment, "short_fact_control", lambda *_: {"exact_match": False}
    )
    tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda *_, **__: "answer")
    results = run_experiment.run_retention_queries(
        None, tokenizer, None, facts, 500, torch.device("cpu"), query_seed=42,
    )
    assert [entry["identifier"] for entry in results] != [fact["identifier"] for fact in facts]
    assert {entry["identifier"] for entry in results} == {fact["identifier"] for fact in facts}
    assert all("position" not in question and "answer" not in question for question in seen)


def test_retrieval_summary_reports_exact_long_range_and_position_accuracy():
    facts = [
        {"identifier": "start", "start": 128},
        {"identifier": "middle", "start": 100_000},
        {"identifier": "end", "start": 199_000},
    ]
    results = [
        {
            "identifier": "start",
            "exact_match": True,
            "distance_from_query_start_tokens": 199_900,
        },
        {
            "identifier": "middle",
            "exact_match": False,
            "distance_from_query_start_tokens": 100_000,
        },
        {
            "identifier": "end",
            "exact_match": True,
            "distance_from_query_start_tokens": 1_100,
        },
    ]

    summary = run_experiment.summarize_retrieval(
        facts, results, target_tokens=200_000, native_position_limit=8_192
    )

    assert summary["exact_match"]["exact_matches"] == 2
    assert summary["exact_match"]["accuracy"] == 2 / 3
    assert summary["long_range_retrieval"]["eligible_attempted_facts"] == 2
    assert summary["long_range_retrieval"]["exact_matches"] == 1
    assert summary["position_accuracy"]["beginning"]["accuracy"] == 1.0
    assert summary["position_accuracy"]["middle"]["accuracy"] == 0.0
    assert summary["position_accuracy"]["end"]["accuracy"] == 1.0
