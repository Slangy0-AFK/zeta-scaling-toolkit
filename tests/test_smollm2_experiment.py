"""Resume behavior tests for the isolated SmolLM2 experiment runner."""

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/context-100k-experiment-v2"))
import run_experiment  # noqa: E402

has_completed_results = run_experiment.has_completed_results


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


def test_exact_value_match_requires_the_answer_to_equal_the_stored_value():
    assert run_experiment.exact_value_match(" 0123456789\n", "0123456789")
    assert not run_experiment.exact_value_match("The stored value is 0123456789.", "0123456789")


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
