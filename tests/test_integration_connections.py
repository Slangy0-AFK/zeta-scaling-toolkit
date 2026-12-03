"""Tests for the no-inference connection bridge."""

import json
import sqlite3
import sys
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/context-100k-experiment-v2"))
import connection_check as bridge  # noqa: E402


def test_event_rejects_bad_identifiers_and_links_actions(tmp_path):
    experiment_id, action_id = uuid.uuid4().hex, uuid.uuid4().hex
    entry = bridge.event(experiment_id, action_id, "rag", "received", {})
    bridge.append_event(tmp_path / "events.jsonl", entry)
    assert json.loads((tmp_path / "events.jsonl").read_text()) == entry
    assert entry["experiment_id"] == experiment_id
    assert entry["action_id"] == action_id
    assert entry["origin"] == "zeta_bridge"
    with pytest.raises(ValueError):
        bridge.event("invalid", action_id, "rag", "received", {})


def test_link_verification_rejects_mismatched_recall_action(tmp_path):
    experiment_id, action_id = uuid.uuid4().hex, uuid.uuid4().hex
    journal = tmp_path / "events.jsonl"
    bridge.append_event(journal, bridge.event(experiment_id, action_id, "zeta", "received", {}))
    observation = {
        "experiment_id": experiment_id,
        "input_metadata": {"action_id": action_id},
        "status": "PASS",
        "native_component_event": False,
    }
    bridge.append_event(
        journal,
        bridge.event(
            experiment_id, action_id, "zeta", "completed", {"recall_observation": observation}
        ),
    )
    bridge.verify_events(journal, experiment_id, action_id, ("zeta",))
    observation["input_metadata"]["action_id"] = uuid.uuid4().hex
    entries = [json.loads(line) for line in journal.read_text().splitlines()]
    entries[-1]["details"]["recall_observation"] = observation
    journal.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    with pytest.raises(ValueError, match="not linked"):
        bridge.verify_events(journal, experiment_id, action_id, ("zeta",))


def test_cache_uses_explicit_hf_home_and_checks_hashes(tmp_path, monkeypatch):
    hashes = {
        "model.safetensors": bridge.WEIGHT_SHA256,
        "tokenizer.json": bridge.TOKENIZER_SHA256,
        "config.json": bridge.CONFIG_SHA256,
    }
    monkeypatch.setattr(bridge, "digest", lambda path: hashes[path.name])
    monkeypatch.setenv("HF_HOME", "previous")
    recall = SimpleNamespace(
        _reference_model_cached=lambda revision: (
            revision == bridge.REVISION and bridge.os.environ["HF_HOME"] == str(tmp_path)
        )
    )
    result = bridge.pinned_model_cache(tmp_path, recall)
    assert result["revision"] == bridge.REVISION
    assert bridge.os.environ["HF_HOME"] == "previous"
    hashes["model.safetensors"] = "wrong"
    with pytest.raises(ValueError, match="hash mismatch"):
        bridge.pinned_model_cache(tmp_path, recall)


def test_mathmesh_requires_matching_native_audit_and_valid_chain(monkeypatch):
    experiment_id, action_id = uuid.uuid4().hex, uuid.uuid4().hex
    monkeypatch.setenv("MATHMESH_EMAIL", "test")
    monkeypatch.setenv("MATHMESH_PASSWORD", "test")
    rows = [
        {
            "row_hash": "hash",
            "seq": 7,
            "server_enforced": False,
            "session_nonce": experiment_id,
            "action": action_id,
            "event_type": "PIPELINE_COMPLETE",
            "gate": "connectivity_probe",
            "details": "test",
        }
    ]

    def request(base, path, payload=None, headers=None):
        if path.endswith("/health"):
            return {"ok": True}
        if path.endswith("/login"):
            return {"access_token": "token"}
        if path.endswith("/recordAudit"):
            assert payload["session_nonce"] == experiment_id
            assert payload["action"] == action_id
            return {"ok": True, "seq": 7, "rowHash": "hash"}
        if path.endswith("/filter"):
            assert payload["criteria"] == {"session_nonce": experiment_id, "action": action_id}
            return rows
        if path.endswith("/verifyAuditChain"):
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(bridge, "request", request)
    assert bridge.mathmesh_probe("http://localhost", experiment_id, action_id)["native_event"]
    rows[0]["server_enforced"] = True
    with pytest.raises(RuntimeError, match="audit event"):
        bridge.mathmesh_probe("http://localhost", experiment_id, action_id)


def test_rag_requires_exact_audit_readback_and_rejects_cache(tmp_path, monkeypatch):
    experiment_id, action_id = uuid.uuid4().hex, uuid.uuid4().hex
    db_path = tmp_path / "rag.sqlite"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute(
            "CREATE TABLE log (request_id TEXT, agent_id TEXT, decision TEXT, payload TEXT, "
            "previous_hash TEXT, entry_hash TEXT, created_at REAL)"
        )
        db.execute(
            "INSERT INTO log VALUES (?, ?, 'release', ?, '', 'hash', 1)",
            (
                experiment_id + ":" + action_id,
                "connection-" + action_id,
                json.dumps({"released": True, "reason": "rag"}),
            ),
        )
        db.commit()
    monkeypatch.setenv("RAG_OPERATOR_KEY", "test")
    result = {"released": True, "reason": "rag"}

    def request(base, path, payload=None, headers=None):
        if path == "/health":
            return {"chain_valid": True}
        if path == "/readyz":
            return {"ok": True}
        if path == "/admin/agent":
            return {"agent_id": payload["agent_id"]}
        if path == "/govern":
            assert payload["request_id"] == experiment_id + ":" + action_id
            return result
        raise AssertionError(path)

    monkeypatch.setattr(bridge, "request", request)
    assert bridge.rag_probe("http://localhost", db_path, experiment_id, action_id)[
        "audit_hash"
    ] == ("hash")
    result["reason"] = "exact_cache"
    with pytest.raises(RuntimeError, match="did not process"):
        bridge.rag_probe("http://localhost", db_path, experiment_id, action_id)


def test_rejects_nonlocal_service():
    with pytest.raises(ValueError):
        bridge.request("http://example.com", "/health")
