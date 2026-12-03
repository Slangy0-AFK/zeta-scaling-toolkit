"""Prepare and verify five private 200K datasets without running inference."""

from __future__ import annotations

import argparse
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

import run_experiment as experiment
import torch
from independent_plan import Dataset, Fact, plan_runs, verify_independence
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer


@dataclass
class PreparedRun:
    seed: int
    target_positions: list[int]
    tokens: list[int]
    facts: list[dict[str, object]]
    corpus_sha256: str


def build_datasets(tokenizer, corpus: Path, seeds: list[int]) -> list[PreparedRun]:
    plans = plan_runs(seeds)
    original = experiment.STAGES, experiment.FACT_POSITIONS, experiment.MAX_POSITIONS
    runs: list[PreparedRun] = []
    try:
        for plan in plans:
            experiment.configure_experiment(200_000, plan["target_positions"])
            tokens, facts, corpus_hash = experiment.build_stream(tokenizer, corpus, plan["seed"])
            if len(tokens) != 200_000:
                raise ValueError("each prepared stream must contain exactly 200,000 tokens")
            runs.append(PreparedRun(plan["seed"], plan["target_positions"], tokens, facts, corpus_hash))
    finally:
        experiment.STAGES, experiment.FACT_POSITIONS, experiment.MAX_POSITIONS = original

    validate_datasets(runs)
    return runs


def validate_datasets(runs: list[PreparedRun]) -> None:
    if any(len(run.tokens) != 200_000 for run in runs):
        raise ValueError("each prepared stream must contain exactly 200,000 tokens")
    checks: list[Dataset] = []
    for run in runs:
        facts: list[Fact] = [
            {
                "identifier": str(fact["identifier"]), "value": str(fact["value"]),
                "start": int(fact["start"]), "end": int(fact["end"]),
            }
            for fact in run.facts
        ]
        checks.append({"seed": run.seed, "facts": facts})
    verify_independence(checks)
    if len({run.corpus_sha256 for run in runs}) != 1:
        raise ValueError("the corpus changed during dataset preparation")
    if len({experiment.token_digest(run.tokens) for run in runs}) != 5:
        raise ValueError("prepared streams must have distinct token hashes")


def write_datasets(output: Path, runs: list[PreparedRun]) -> None:
    validate_datasets(runs)
    manifest = []
    evidence = [output / "preparation.json"]
    for index, run in enumerate(runs, 1):
        directory = output / f"run-{index:02d}"
        directory.mkdir(mode=0o700)
        stream_path = directory / "stream.safetensors"
        stream_hash = experiment.token_digest(run.tokens)
        save_file(
            {"input_ids": torch.tensor(run.tokens, dtype=torch.int64)},
            str(stream_path),
            metadata={"token_count": "200000", "stream_sha256": stream_hash,
                      "tokenizer_sha256": experiment.TOKENIZER_SHA256,
                      "model_revision": experiment.REVISION},
        )
        with stream_path.open("rb") as stream:
            os.fsync(stream.fileno())
        if load_file(str(stream_path), device="cpu")["input_ids"].tolist() != run.tokens:
            raise RuntimeError(f"saved stream failed verification: {directory.name}")
        truth_path = directory / "ground-truth.json"
        truth = {"seed": run.seed, "stream_sha256": stream_hash, "facts": run.facts}
        experiment.safe_write_json(truth_path, truth)
        if json.loads(truth_path.read_text(encoding="utf-8")) != truth:
            raise RuntimeError(f"saved ground truth failed verification: {directory.name}")
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        evidence.extend((stream_path, truth_path))
        manifest.append({
            "run": index, "seed": run.seed, "target_positions": run.target_positions,
            "stream_sha256": stream_hash, "corpus_sha256": run.corpus_sha256,
            "stream_file": str(stream_path.relative_to(output)),
            "ground_truth_file": str(truth_path.relative_to(output)),
        })
    manifest_path = output / "manifest.json"
    experiment.safe_write_json(
        manifest_path,
        {"status": "prepared_not_executed", "model_revision": experiment.REVISION,
         "weights_sha256": experiment.WEIGHT_SHA256,
         "tokenizer_sha256": experiment.TOKENIZER_SHA256, "runs": manifest},
    )
    evidence.append(manifest_path)
    index_path = output / "SHA256SUMS"
    with index_path.open("x", encoding="utf-8") as index_file:
        for path in evidence:
            index_file.write(f"{experiment.digest(path)}  {path.relative_to(output)}\n")
        index_file.flush()
        os.fsync(index_file.fileno())
    directory_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    for line in index_path.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if experiment.digest(output / relative) != expected:
            raise RuntimeError(f"prepared evidence hash mismatch: {relative}")


def verify_prepared_run(output: Path, index: int, expected_run: PreparedRun) -> None:
    if not 1 <= index <= 5:
        raise ValueError("prepared run index must be between 1 and 5")
    output = output.resolve()
    expected_paths = {"manifest.json", "preparation.json"} | {
        f"run-{number:02d}/{name}"
        for number in range(1, 6)
        for name in ("stream.safetensors", "ground-truth.json")
    }
    indexed = set()
    for line in (output / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if relative not in expected_paths or relative in indexed:
            raise ValueError("prepared evidence index has unexpected or duplicate paths")
        path = (output / relative).resolve()
        if not path.is_relative_to(output) or experiment.digest(path) != expected:
            raise ValueError(f"prepared evidence hash mismatch: {relative}")
        indexed.add(relative)
    if indexed != expected_paths:
        raise ValueError("prepared evidence index is incomplete")

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "prepared_not_executed"
        or manifest.get("model_revision") != experiment.REVISION
        or manifest.get("weights_sha256") != experiment.WEIGHT_SHA256
        or manifest.get("tokenizer_sha256") != experiment.TOKENIZER_SHA256
        or len(manifest.get("runs", [])) != 5
    ):
        raise ValueError("prepared manifest does not match the pinned experiment")
    checks: list[Dataset] = []
    stream_hashes = set()
    for number, record in enumerate(manifest["runs"], 1):
        prefix = f"run-{number:02d}"
        if (
            record.get("run") != number
            or record.get("stream_file") != f"{prefix}/stream.safetensors"
            or record.get("ground_truth_file") != f"{prefix}/ground-truth.json"
            or record.get("corpus_sha256") != expected_run.corpus_sha256
        ):
            raise ValueError("prepared run provenance does not match the experiment")
        truth = json.loads((output / record["ground_truth_file"]).read_text(encoding="utf-8"))
        if truth.get("seed") != record.get("seed") or truth.get("stream_sha256") != record.get("stream_sha256"):
            raise ValueError("prepared ground truth does not match its manifest")
        stream_path = output / record["stream_file"]
        with safe_open(str(stream_path), framework="pt", device="cpu") as source:
            metadata = source.metadata()
        tokens = load_file(str(stream_path), device="cpu")["input_ids"].tolist()
        token_hash = experiment.token_digest(tokens)
        if (
            len(tokens) != 200_000
            or metadata is None
            or metadata.get("token_count") != "200000"
            or metadata.get("stream_sha256") != token_hash
            or metadata.get("tokenizer_sha256") != experiment.TOKENIZER_SHA256
            or metadata.get("model_revision") != experiment.REVISION
            or token_hash != record.get("stream_sha256")
            or token_hash in stream_hashes
        ):
            raise ValueError("prepared stream contents or metadata are inconsistent")
        stream_hashes.add(token_hash)
        facts: list[Fact] = [
            {"identifier": str(fact["identifier"]), "value": str(fact["value"]),
             "start": int(fact["start"]), "end": int(fact["end"])}
            for fact in truth["facts"]
        ]
        checks.append({"seed": truth["seed"], "facts": facts})
        if number == index and (
            record.get("seed") != expected_run.seed
            or record.get("target_positions") != expected_run.target_positions
            or tokens != expected_run.tokens
            or truth["facts"] != expected_run.facts
        ):
            raise ValueError("rebuilt stream or ground truth differs from prepared run")
    verify_independence(checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=experiment.DEFAULT_CORPUS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs=5)
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else []
    while len(seeds) < 5:
        seed = secrets.randbits(64)
        if seed not in seeds:
            seeds.append(seed)
    plan_runs(seeds)
    for filename, expected in (
        ("model.safetensors", experiment.WEIGHT_SHA256),
        ("tokenizer.json", experiment.TOKENIZER_SHA256),
        ("config.json", experiment.CONFIG_SHA256),
    ):
        if experiment.digest(args.snapshot / filename) != expected:
            raise ValueError(f"pinned snapshot hash mismatch: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.snapshot, local_files_only=True, trust_remote_code=False
    )
    output = args.output_dir.resolve()
    output.mkdir(mode=0o700, exist_ok=False)
    experiment.safe_write_json(output / "preparation.json", {"seeds": seeds})
    try:
        runs = build_datasets(tokenizer, args.corpus, seeds)
        write_datasets(output, runs)
    except Exception as exc:
        experiment.safe_write_json(
            output / "failure.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        )
        raise
    print(f"Prepared and verified five datasets in {output}; no inference was run.")


if __name__ == "__main__":
    main()
