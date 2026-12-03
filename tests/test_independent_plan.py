"""Tests for independent five-run placement and ground-truth checks."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/context-100k-experiment-v2"))
from independent_plan import plan_runs, verify_independence  # noqa: E402


def test_five_seeded_plans_are_reproducible_and_disjoint():
    seeds = [1, 2, 3, 4, 5]
    plans = plan_runs(seeds)
    assert plans == plan_runs(seeds)
    positions = [position for plan in plans for position in plan["target_positions"]]
    assert len(positions) == len(set(positions)) == 25
    with pytest.raises(ValueError, match="distinct"):
        plan_runs([1, 2, 3, 4, 4])


def test_independence_checks_actual_positions_and_values():
    runs = []
    for index, plan in enumerate(plan_runs([11, 12, 13, 14, 15])):
        facts = [
            {"identifier": f"id-{index}-{offset}", "value": f"value-{index}-{offset}",
             "start": position, "end": position + 5}
            for offset, position in enumerate(plan["target_positions"])
        ]
        runs.append({"seed": plan["seed"], "facts": facts})
    verify_independence(runs)
    runs[1]["facts"][0]["start"] = runs[0]["facts"][0]["start"]
    runs[1]["facts"][0]["end"] = runs[0]["facts"][0]["end"]
    with pytest.raises(ValueError, match="positions"):
        verify_independence(runs)


def test_prepare_builds_and_checks_all_actual_streams_before_returning(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import prepare_independent_datasets
    import run_experiment

    original_config = (
        run_experiment.STAGES, run_experiment.FACT_POSITIONS, run_experiment.MAX_POSITIONS
    )

    def build_stream(_tokenizer, _corpus, seed):
        facts = [
            {"identifier": f"id-{seed}-{position}", "value": f"value-{seed}-{position}",
             "start": position, "end": position + 5}
            for position in run_experiment.FACT_POSITIONS
        ]
        return [seed] * 200_000, facts, "corpus-hash"

    monkeypatch.setattr(run_experiment, "build_stream", build_stream)
    prepared = prepare_independent_datasets.build_datasets(None, tmp_path, [1, 2, 3, 4, 5])
    assert len(prepared) == 5
    assert all(len(run.tokens) == 200_000 for run in prepared)
    assert (
        run_experiment.STAGES, run_experiment.FACT_POSITIONS, run_experiment.MAX_POSITIONS
    ) == original_config

    def duplicate_stream(tokenizer, corpus, seed):
        tokens, facts, corpus_hash = build_stream(tokenizer, corpus, seed)
        facts[0]["value"] = "reused"
        return tokens, facts, corpus_hash

    monkeypatch.setattr(run_experiment, "build_stream", duplicate_stream)
    with pytest.raises(ValueError, match="must not be reused"):
        prepare_independent_datasets.build_datasets(None, tmp_path, [1, 2, 3, 4, 5])
    assert (
        run_experiment.STAGES, run_experiment.FACT_POSITIONS, run_experiment.MAX_POSITIONS
    ) == original_config


def test_prepared_evidence_separates_truth_and_has_verified_hashes(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import prepare_independent_datasets as prepare

    output = tmp_path / "prepared"
    output.mkdir()
    (output / "preparation.json").write_text('{"seeds": [1, 2, 3, 4, 5]}')
    plans = plan_runs([1, 2, 3, 4, 5])
    runs = [
        prepare.PreparedRun(
            seed=plan["seed"], target_positions=plan["target_positions"],
            tokens=[plan["seed"]] * 200_000,
            facts=[{"identifier": f"fact-{plan['seed']}-{position}",
                    "value": f"secret-{plan['seed']}-{position}",
                    "start": position, "end": position + 5}
                   for position in plan["target_positions"]],
            corpus_sha256="corpus",
        )
        for plan in plans
    ]
    prepare.write_datasets(output, runs)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "prepared_not_executed"
    assert len(manifest["runs"]) == 5
    assert "secret-" not in (output / "manifest.json").read_text()
    entries = (output / "SHA256SUMS").read_text().splitlines()
    assert len(entries) == 12
    for entry in entries:
        expected, relative = entry.split("  ", 1)
        assert hashlib.sha256((output / relative).read_bytes()).hexdigest() == expected
    prepare.verify_prepared_run(output, 2, runs[1])
    truth = output / "run-02/ground-truth.json"
    truth.write_text(truth.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare.verify_prepared_run(output, 2, runs[1])
