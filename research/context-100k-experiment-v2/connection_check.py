"""Check integration connections without loading or running the model."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sqlite3
import sys
import urllib.request
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from coordinated_preflight import local_url
from run_experiment import (
    CONFIG_SHA256,
    MODEL_ID,
    REVISION,
    TOKENIZER_SHA256,
    WEIGHT_SHA256,
    digest,
)

COMPONENTS = ("recall", "zeta", "mathmesh", "stability", "rag")


def event(experiment_id: str, action_id: str, component: str, status: str, details: dict) -> dict:
    for identifier in (experiment_id, action_id):
        if uuid.UUID(identifier).hex != identifier:
            raise ValueError("experiment and action IDs must be lowercase UUID hex strings")
    if component not in COMPONENTS or status not in {"received", "completed", "error"}:
        raise ValueError("invalid event component or status")
    return {
        "schema_version": 1,
        "event_id": uuid.uuid4().hex,
        "experiment_id": experiment_id,
        "action_id": action_id,
        "component": component,
        "operation": "connectivity_probe",
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "origin": "zeta_bridge",
        "details": details,
    }


def append_event(path: Path, entry: dict) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(entry, sort_keys=True) + "\n")
        output.flush()
        os.fsync(output.fileno())


def verify_events(
    path: Path, experiment_id: str, action_id: str, components: tuple[str, ...]
) -> None:
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(entries) != 2 * len(components):
        raise ValueError("connection journal has an unexpected number of events")
    for index, component in enumerate(components):
        received, completed = entries[index * 2 : index * 2 + 2]
        for entry, status in ((received, "received"), (completed, "completed")):
            if (
                entry["experiment_id"] != experiment_id
                or entry["action_id"] != action_id
                or entry["component"] != component
                or entry["status"] != status
                or entry["origin"] != "zeta_bridge"
            ):
                raise ValueError("connection journal contains a mismatched event")
        observation = completed["details"]["recall_observation"]
        if (
            observation["experiment_id"] != experiment_id
            or observation["input_metadata"]["action_id"] != action_id
            or observation["status"] != "PASS"
            or observation["native_component_event"] is not False
        ):
            raise ValueError("Recall observation is not linked to the connection event")
        if component in {"mathmesh", "rag"}:
            result = completed["details"]["result"]
            if (
                result.get("native_event") is not True
                or result.get("audit_chain_verified") is not True
            ):
                raise ValueError("native audit verification is missing")
            audit = result["audit_record"]
            if component == "mathmesh" and (
                audit["session_nonce"] != experiment_id or audit["action"] != action_id
            ):
                raise ValueError("MathMesh audit does not match the shared IDs")
            if component == "rag" and audit["request_id"] != experiment_id + ":" + action_id:
                raise ValueError("RAG request ID does not match the shared IDs")


def request(base: str, path: str, payload: dict | None = None, headers: dict | None = None) -> Any:
    base = local_url(base)
    request_headers = {"Content-Type": "application/json", **(headers or {})}
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers=request_headers)
    with urllib.request.urlopen(req, timeout=15) as response:
        return json.load(response)


def pinned_model_cache(hf_home: Path, recall: Any) -> dict:
    model_dir = "models--" + MODEL_ID.replace("/", "--")
    snapshot = hf_home / "hub" / model_dir / "snapshots" / REVISION
    expected = {
        "model.safetensors": WEIGHT_SHA256,
        "tokenizer.json": TOKENIZER_SHA256,
        "config.json": CONFIG_SHA256,
    }
    for name, expected_hash in expected.items():
        if digest(snapshot / name) != expected_hash:
            raise ValueError(f"pinned snapshot hash mismatch: {name}")
    old_home = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(hf_home)
    try:
        if not recall._reference_model_cached(REVISION):
            raise RuntimeError("Recall did not detect the configured model cache")
    finally:
        if old_home is None:
            del os.environ["HF_HOME"]
        else:
            os.environ["HF_HOME"] = old_home
    return {"model_id": MODEL_ID, "revision": REVISION, "snapshot": str(snapshot)}


def mathmesh_probe(base: str, experiment_id: str, action_id: str) -> dict:
    if request(base, "/api/health") != {"ok": True}:
        raise RuntimeError("MathMesh health response is invalid")
    login = request(
        base,
        "/api/auth/login",
        {"email": os.environ["MATHMESH_EMAIL"], "password": os.environ["MATHMESH_PASSWORD"]},
    )
    headers = {"Authorization": f"Bearer {login['access_token']}"}
    written = request(
        base,
        "/api/functions/recordAudit",
        {
            "event_type": "PIPELINE_COMPLETE",
            "agent_id": experiment_id,
            "session_nonce": experiment_id,
            "action": action_id,
            "gate": "connectivity_probe",
            "details": "Synthetic connection check; no model inference.",
        },
        headers,
    )
    if written.get("ok") is not True:
        raise RuntimeError("MathMesh did not acknowledge the audit event")
    rows = request(
        base,
        "/api/entities/AuditLog/filter",
        {"criteria": {"session_nonce": experiment_id, "action": action_id}, "limit": 10},
        headers,
    )
    matches = [
        row
        for row in rows
        if row.get("row_hash") == written.get("rowHash")
        and row.get("seq") == written.get("seq")
        and row.get("server_enforced") is False
    ]
    chain = request(base, "/api/functions/verifyAuditChain", {}, headers)
    if len(matches) != 1 or chain.get("ok") is not True:
        raise RuntimeError("MathMesh audit event or chain did not verify")
    return {
        "native_event": True,
        "server_enforced": False,
        "audit_sequence": written["seq"],
        "audit_hash": written["rowHash"],
        "audit_chain_verified": True,
        "audit_record": {
            key: matches[0][key]
            for key in (
                "seq",
                "row_hash",
                "session_nonce",
                "action",
                "event_type",
                "gate",
                "details",
                "server_enforced",
            )
        },
    }


def rag_probe(base: str, db_path: Path, experiment_id: str, action_id: str) -> dict:
    if request(base, "/health").get("chain_valid") is not True:
        raise RuntimeError("RAG audit chain is invalid")
    if request(base, "/readyz").get("ok") is not True:
        raise RuntimeError("RAG is not ready")
    key = os.environ["RAG_OPERATOR_KEY"]
    agent_id = "connection-" + action_id
    request_id = experiment_id + ":" + action_id
    headers = {"x-operator-key": key}
    registration = request(
        base, "/admin/agent", {"agent_id": agent_id, "initial_balance": 1}, headers
    )
    if registration.get("agent_id") != agent_id:
        raise RuntimeError("RAG agent registration did not match")
    source = f"Connection marker {action_id} is available for this synthetic probe."
    result = request(
        base,
        "/govern",
        {
            "agent_id": agent_id,
            "request_id": request_id,
            "query": f"Is the connection marker {action_id} available?",
            "source_chunks": [source],
            "answer": source,
        },
    )
    if result.get("released") is not True or result.get("reason") != "rag":
        raise RuntimeError(f"RAG did not process the synthetic input: {result!r}")
    if not db_path.is_file():
        raise FileNotFoundError(f"RAG audit database not found: {db_path}")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            "SELECT request_id, agent_id, decision, payload, previous_hash, entry_hash, "
            "created_at FROM log WHERE request_id = ? AND agent_id = ?",
            (request_id, agent_id),
        ).fetchall()
    if len(rows) != 1 or rows[0][2] != "release" or json.loads(rows[0][3]) != result:
        raise RuntimeError("RAG audit readback did not match the probe")
    if request(base, "/health").get("chain_valid") is not True:
        raise RuntimeError("RAG audit chain failed after the probe")
    return {
        "native_event": True,
        "request_id": request_id,
        "audit_hash": rows[0][5],
        "audit_chain_verified": True,
        "synthetic_answer": True,
        "audit_record": dict(
            zip(
                (
                    "request_id",
                    "agent_id",
                    "decision",
                    "payload",
                    "previous_hash",
                    "entry_hash",
                    "created_at",
                ),
                rows[0],
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recall-source", type=Path, required=True)
    parser.add_argument("--stability-source", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument("--mathmesh-url", required=True)
    parser.add_argument("--rag-url", required=True)
    parser.add_argument("--rag-db", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--component", choices=(*COMPONENTS, "all"), required=True)
    parser.add_argument("--experiment-id")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    journal = args.output_dir / "events.jsonl"
    sys.path.insert(0, str(args.recall_source.resolve()))
    recall = importlib.import_module("recall_harness")
    zeta_adapter = importlib.import_module("adapters.zeta_adapter")
    stability_adapter = importlib.import_module("adapters.stability_adapter")
    experiment_id = args.experiment_id or uuid.uuid4().hex
    if uuid.UUID(experiment_id).hex != experiment_id:
        raise ValueError("--experiment-id must be lowercase, 32-character UUID hex")
    action_id = uuid.uuid4().hex

    def recall_probe() -> dict:
        return pinned_model_cache(args.hf_home, recall)

    def zeta_probe() -> dict:
        adapter = zeta_adapter.ZetaToolkitAdapter(Path(__file__).resolve().parents[2], "0.5.1")
        return adapter.health()

    def stability_probe() -> dict:
        adapter = stability_adapter.StabilityAdapter(args.stability_source)
        return adapter.execute("advisory_recommendation", {"workload_scale": 32})

    probes = {
        "recall": recall_probe,
        "zeta": zeta_probe,
        "mathmesh": lambda: mathmesh_probe(args.mathmesh_url, experiment_id, action_id),
        "stability": stability_probe,
        "rag": lambda: rag_probe(args.rag_url, args.rag_db, experiment_id, action_id),
    }
    selected = COMPONENTS if args.component == "all" else (args.component,)
    for component in selected:
        append_event(journal, event(experiment_id, action_id, component, "received", {}))
        observations: list[dict] = []
        result = recall._run_adapter(
            component,
            probes[component],
            observations,
            experiment_id,
            operation_name="connectivity_probe",
            input_metadata={"action_id": action_id},
        )
        if result["status"] != "PASS":
            append_event(
                journal,
                event(experiment_id, action_id, component, "error", result["details"]),
            )
            raise RuntimeError(f"{component} connection failed: {result['details']}")
        append_event(
            journal,
            event(
                experiment_id,
                action_id,
                component,
                "completed",
                {"result": result["details"], "recall_observation": observations[-1]},
            ),
        )
    verify_events(journal, experiment_id, action_id, tuple(selected))
    print(json.dumps({"experiment_id": experiment_id, "action_id": action_id, "status": "PASS"}))


if __name__ == "__main__":
    main()
