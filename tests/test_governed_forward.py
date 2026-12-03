"""Fail-closed per-forward governance tests."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/context-100k-experiment-v2"))
from governed_forward import GovernedForward, RefreshingAdmission  # noqa: E402
from governed_recovery import (  # noqa: E402
    record_evidence_prefixes,
    snapshot_rag_database,
    verify_event_coverage,
    verify_evidence_index,
    verify_evidence_prefixes,
    verify_governance_snapshot,
    write_evidence_index,
)

POLICY = {
    "max_tokens_per_request": 6000, "max_tokens_per_window": 40000,
    "token_window_seconds": 3600, "window_seconds": 60, "max_runs_per_window": 20,
    "loop_repeat_limit": 3, "enforce_token_budget": True, "require_agent_key": True,
    "require_grounding": True, "kill_all": False,
}


class Tokenizer:
    def decode(self, tokens, **_):
        return "x" * len(tokens)


def test_admission_refreshes_authentication_before_server_session_expires():
    now = [0.0]
    logins = []
    admissions = []
    refreshes = []

    def login():
        logins.append(len(logins) + 1)
        return f"token-{logins[-1]}"

    def admit(token, session):
        admissions.append((token, session))
        return {"admitted": True}

    client = RefreshingAdmission(login, admit, lambda session: refreshes.append(session),
                                 clock=lambda: now[0])
    client("first")
    now[0] = 11 * 3600 - 1
    client("second")
    now[0] += 1
    client("third")
    assert admissions == [("token-1", "first"), ("token-1", "second"), ("token-2", "third")]
    assert refreshes == ["first", "third"]


def test_admission_does_not_run_if_refresh_fails():
    client = RefreshingAdmission(
        lambda: None,
        lambda *_: pytest.fail("admission ran without authentication"),
        lambda *_: pytest.fail("invalid login was recorded as successful"),
    )
    with pytest.raises(RuntimeError, match="did not return an access token"):
        client("run")


def make_governor(tmp_path, *, admitted=True, policy=POLICY, budget_override=None):
    calls = []

    def admit(_session):
        return {"admitted": admitted, "authenticated": admitted, "policy": policy,
                "haltedAt": "Tool Gate", "ticket": "ticket"}

    def budget(request):
        calls.append(request)
        if budget_override:
            return budget_override(request)
        if request["operation"] == "reserve":
            return {"allowed": True, "requested": request["minimumInputTokens"] + 256,
                    "reservationId": "reservation"}
        usage = request["conservativeUsage"]
        return {"usageSource": "conservative", "tokens": usage["input"] + usage["output"]}

    governor = GovernedForward("agent", "run", tmp_path / "events.jsonl", admit, budget)
    return governor, calls


def test_forward_is_admitted_reserved_and_settled_with_context(tmp_path):
    governor, calls = make_governor(tmp_path)
    invoked = []
    tokens = torch.tensor([[1, 2]])
    mask = torch.ones((1, 1, 2, 5))

    def forward(*args, **kwargs):
        invoked.append((args, kwargs))
        return "result"

    assert governor.forward(forward, Tokenizer(), tokens, attention_mask=mask) == "result"
    assert len(invoked) == 1
    assert [call["operation"] for call in calls] == ["reserve", "settle"]
    assert calls[0]["minimumInputTokens"] == 5
    assert calls[0]["runId"] == calls[1]["runId"]
    assert calls[0]["runId"].startswith("run:")
    assert calls[1]["conservativeUsage"] == {"input": 5, "output": 1}
    events = [json.loads(line) for line in governor.journal.read_text().splitlines()]
    assert [event["phase"] for event in events] == [
        "admission", "reservation", "forward_started", "settled", "forward_completed"
    ]
    assert events[0]["input_tokens"] == 2
    assert events[0]["logical_input_tokens"] == 5
    assert events[0]["ticket_sha256"]
    assert "ticket" not in events[0]
    assert events[1]["seconds"] >= 0
    assert governor.consume_completed_block(2) == events[0]["block"]
    with pytest.raises(RuntimeError, match="matching completed"):
        governor.consume_completed_block(2)


@pytest.mark.parametrize("admitted,policy", [(False, POLICY), (True, {**POLICY, "max_tokens_per_request": 6001})])
def test_denial_or_changed_policy_never_executes_forward(tmp_path, admitted, policy):
    governor, calls = make_governor(tmp_path, admitted=admitted, policy=policy)
    invoked = []
    with pytest.raises((PermissionError, RuntimeError)):
        governor.forward(lambda *_: invoked.append(True), Tokenizer(), torch.tensor([[1]]))
    assert not invoked
    assert not calls


def test_failed_forward_settles_full_reservation_without_refund(tmp_path):
    governor, calls = make_governor(tmp_path)

    def fail(*_):
        raise ValueError("model failed")

    with pytest.raises(ValueError, match="model failed"):
        governor.forward(fail, Tokenizer(), torch.tensor([[1, 2]]))
    assert calls[-1]["operation"] == "settle"
    assert calls[-1]["conservativeUsage"] == {"input": 2, "output": 256}
    assert json.loads(governor.journal.read_text().splitlines()[-1])["phase"] == "forward_failed"


def test_reservation_denial_never_executes_forward(tmp_path):
    governor, calls = make_governor(
        tmp_path, budget_override=lambda _: {"allowed": False, "requested": 6001}
    )
    invoked = []
    with pytest.raises(PermissionError, match="per-request"):
        governor.forward(lambda *_: invoked.append(True), Tokenizer(), torch.tensor([[1]]))
    assert not invoked
    assert len(calls) == 1


def test_invalid_reservation_denial_does_not_schedule_a_retry(tmp_path):
    governor, _ = make_governor(
        tmp_path, budget_override=lambda _: {"allowed": False, "requested": None}
    )
    with pytest.raises(RuntimeError, match="invalid MathMesh reservation denial"):
        governor.forward(lambda *_: pytest.fail("forward executed"), Tokenizer(), torch.tensor([[1]]))


def test_budget_retry_has_a_distinct_auditable_admission_session(tmp_path):
    sessions = []
    requests = []
    now = [0.0]

    def admit(session):
        sessions.append(session)
        return {"admitted": True, "authenticated": True, "policy": POLICY,
                "ticket": f"ticket-{len(sessions)}"}

    def budget(request):
        requests.append(request)
        if request["operation"] == "reserve" and len(requests) == 1:
            return {"allowed": False, "requested": 257}
        if request["operation"] == "reserve":
            return {"allowed": True, "requested": 257, "reservationId": "second"}
        return {"usageSource": "conservative", "tokens": 2}

    def sleep(seconds):
        now[0] += seconds

    governor = GovernedForward(
        "agent", "run", tmp_path / "events.jsonl", admit, budget, sleep=sleep,
        clock=lambda: now[0],
    )
    governor.forward(lambda *_: None, Tokenizer(), torch.tensor([[1]]))
    assert len(sessions) == 2 and sessions[0] != sessions[1]
    assert requests[0]["runId"] == sessions[0]
    assert requests[1]["runId"] == requests[2]["runId"] == sessions[1]
    events = [json.loads(line) for line in governor.journal.read_text().splitlines()]
    assert [event["session"] for event in events if event["phase"] == "admission"] == sessions


def test_settlement_failure_stops_after_one_forward(tmp_path):
    def budget(request):
        if request["operation"] == "reserve":
            return {"allowed": True, "requested": 257, "reservationId": "reservation"}
        raise RuntimeError("ledger unavailable")

    governor, _ = make_governor(tmp_path, budget_override=budget)
    invoked = []
    with pytest.raises(RuntimeError, match="ledger unavailable"):
        governor.forward(lambda *_: invoked.append(True), Tokenizer(), torch.tensor([[1]]))
    assert invoked == [True]
    assert json.loads(governor.journal.read_text().splitlines()[-1])["phase"] == "settlement_failed"


def test_fourth_identical_forward_waits_for_loop_window(tmp_path):
    governor, calls = make_governor(tmp_path)
    now = [0.0]
    waits = []
    governor.clock = lambda: now[0]

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    governor.sleep = sleep
    for _ in range(4):
        governor.forward(lambda *_: None, Tokenizer(), torch.tensor([[1]]))
    assert waits == [60.5]
    assert len([call for call in calls if call["operation"] == "settle"]) == 4
    assert len({call["runId"] for call in calls if call["operation"] == "settle"}) == 4
    events = [json.loads(line) for line in governor.journal.read_text().splitlines()]
    recorded_waits = [event for event in events if event["phase"] == "scheduled_wait_completed"]
    assert len(recorded_waits) == 1
    assert recorded_waits[0]["elapsed_seconds"] == 60.5


def test_checkpoint_evidence_prefix_survives_append_but_rejects_tampering(tmp_path):
    log = tmp_path / "events.jsonl"
    log.write_text("first\n")
    index = record_evidence_prefixes(tmp_path, [log])
    log.write_text("first\nsecond\n")
    verify_evidence_prefixes(tmp_path, index)
    log.write_text("other\nsecond\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_evidence_prefixes(tmp_path, index)
    log.write_text("x")
    with pytest.raises(ValueError, match="truncated"):
        verify_evidence_prefixes(tmp_path, index)
    with pytest.raises(ValueError, match="outside"):
        record_evidence_prefixes(tmp_path, [tmp_path.parent / "outside"])


def test_rag_snapshot_includes_live_wal_and_rejects_other_streams(tmp_path):
    source = tmp_path / "live.db"
    snapshot = tmp_path / "evidence" / "rag.db"
    chunks = [{"token_start": 0, "token_end": 2, "token_ids": [1, 2], "text": "ab"}]
    token_hash = hashlib.sha256(b"[1,2]").hexdigest()
    manifest_hash = hashlib.sha256(
        json.dumps(chunks, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    with closing(sqlite3.connect(source)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE streams (stream_id TEXT, token_count INTEGER, "
                   "token_sha256 TEXT, manifest_sha256 TEXT)")
        db.execute("CREATE TABLE stream_chunks (stream_id TEXT, chunk_index INTEGER, "
                   "token_start INTEGER, token_end INTEGER, token_ids TEXT, text TEXT)")
        db.execute("CREATE TABLE stream_search_index (stream_id TEXT, text TEXT)")
        db.execute("INSERT INTO streams VALUES (?, ?, ?, ?)", ("run", 2, token_hash, manifest_hash))
        db.execute("INSERT INTO stream_chunks VALUES (?, ?, ?, ?, ?, ?)", ("run", 0, 0, 2, "[1,2]", "ab"))
        db.execute("INSERT INTO stream_search_index VALUES (?, ?)", ("run", "ab"))
        db.commit()
        snapshot_rag_database(source, snapshot, stream_id="run", token_count=2,
                              token_sha256=token_hash, manifest_sha256=manifest_hash)
        with closing(sqlite3.connect(snapshot)) as saved:
            assert saved.execute("SELECT * FROM streams").fetchall() == [
                ("run", 2, token_hash, manifest_hash)
            ]
        db.execute("UPDATE stream_chunks SET text = 'tampered'")
        db.commit()
        with pytest.raises(ValueError, match="contents do not match"):
            snapshot_rag_database(source, tmp_path / "tampered.db", stream_id="run", token_count=2,
                                  token_sha256=token_hash, manifest_sha256=manifest_hash)
        db.execute("UPDATE stream_chunks SET text = 'ab'")
        db.execute("INSERT INTO streams VALUES (?, ?, ?, ?)", ("other", 1, "x", "y"))
        db.commit()
        with pytest.raises(ValueError, match="exactly the expected stream"):
            snapshot_rag_database(source, tmp_path / "bad.db", stream_id="run", token_count=2,
                                  token_sha256=token_hash, manifest_sha256=manifest_hash)
    assert not (tmp_path / "bad.db").exists()
    with pytest.raises(FileExistsError):
        snapshot_rag_database(source, snapshot, stream_id="run", token_count=2,
                              token_sha256=token_hash, manifest_sha256=manifest_hash)


def test_evidence_index_detects_changes_extra_files_and_symlinks(tmp_path):
    (tmp_path / "evidence").mkdir()
    evidence = tmp_path / "evidence" / "events.jsonl"
    evidence.write_text("first\n", encoding="utf-8")
    write_evidence_index(tmp_path)
    verify_evidence_index(tmp_path)
    subprocess.run(["sha256sum", "--check", "SHA256SUMS"], cwd=tmp_path, check=True, capture_output=True)
    with pytest.raises(FileExistsError):
        write_evidence_index(tmp_path)
    evidence.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_evidence_index(tmp_path)
    evidence.write_text("first\n", encoding="utf-8")
    extra = tmp_path / "extra"
    extra.write_text("new\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly"):
        verify_evidence_index(tmp_path)
    extra.unlink()
    extra.symlink_to(evidence)
    with pytest.raises(ValueError, match="symbolic link"):
        verify_evidence_index(tmp_path)


def test_recovery_reconciles_every_forward_and_rejects_missing_or_orphaned_records(tmp_path):
    governor, _ = make_governor(tmp_path)
    governor.forward(lambda *_: None, Tokenizer(), torch.tensor([[1]]))
    events = [json.loads(line) for line in governor.journal.read_text().splitlines()]
    admission, reservation = events[:2]
    session = admission["session"]
    common = {"session": session, "action": "zeta_retrieval"}
    snapshot = {
        "chain": {"ok": True, "checked": 3},
        "records": [
            {**common, "entity": "AdmissionTicket", "consumed": True, "rejected": False,
             "ticket_sha256": admission["ticket_sha256"]},
            {**common, "entity": "TokenSpend", "id": reservation["reservation_id"],
             "phase": "actual", "usage_source": "conservative", "tokens_in": 1,
             "tokens_out": 1, "tokens_total": 2},
            *[{**common, "entity": "AuditLog", "event_type": kind, "row_hash": "hash",
               "server_enforced": True}
              for kind in ("ADMISSION_PASS", "TOKEN_RESERVED", "TOKEN_RECONCILED")],
        ],
    }
    assert verify_governance_snapshot(events, snapshot, experiment="run", agent="agent") == {
        "attempts": 1, "completed": 1, "failed": 0, "denied": 0,
    }
    def interrupt(_seconds):
        raise KeyboardInterrupt
    governor.sleep = interrupt
    with pytest.raises(KeyboardInterrupt):
        governor.wait("waiting", 60, "loop window")
    interrupted = [json.loads(line) for line in governor.journal.read_text().splitlines()]
    assert verify_governance_snapshot(
        interrupted, snapshot, experiment="run", agent="agent"
    )["completed"] == 1
    with pytest.raises(ValueError, match="settlement"):
        verify_governance_snapshot(events[:-1], snapshot, experiment="run", agent="agent")
    snapshot["records"].append({**common, "session": "run:orphan:1", "entity": "AuditLog"})
    with pytest.raises(ValueError, match="sessions differ"):
        verify_governance_snapshot(events, snapshot, experiment="run", agent="agent")


def test_recovery_reconciles_authoritative_denial_without_inference(tmp_path):
    governor, _ = make_governor(tmp_path, admitted=False)
    with pytest.raises(PermissionError):
        governor.forward(lambda *_: pytest.fail("denied forward ran"), Tokenizer(), torch.tensor([[1]]))
    events = [json.loads(line) for line in governor.journal.read_text().splitlines()]
    snapshot = {
        "chain": {"ok": True, "checked": 1},
        "records": [
            {"session": events[0]["session"], "action": "zeta_retrieval", "entity": "AuditLog",
             "event_type": "TOOL_GATE_DENIED", "row_hash": "hash", "server_enforced": True},
        ],
    }
    assert verify_governance_snapshot(events, snapshot, experiment="run", agent="agent")["denied"] == 1


def test_cross_system_coverage_rejects_missing_or_duplicated_deliveries():
    def event(event_id, repository, operation, **extra):
        return {"event_id": event_id, "experiment_id": "run", "action_id": "attempt",
                "repository": repository, "operation": operation, **extra}

    zeta = [event("z", "zeta-scaling-toolkit", "model_block_forward",
                  details={"mathmesh_block": "block", "input_tokens": 2})]
    math = [event("m", "mathmesh-governor", "forward_completed",
                  phase="forward_completed", block="block", input_tokens=2)]
    stability = [
        event("s", "System-Stability-Toolkit", "resource_sample",
              details={"source_event_id": "m", "mathmesh_block": "block"}),
        event("s2", "System-Stability-Toolkit", "zeta_event_received",
              details={"source_event_id": "z"}),
    ]
    rag = [
        event("r1", "deterministic-rag-governor", "/admin/streams", status="completed"),
        event("r2", "deterministic-rag-governor", "/streams/search", status="completed"),
    ]
    sources = zeta + math + stability + rag
    recall = []
    for source in sources:
        details = {"source_event_id": source["event_id"], "source_operation": source["operation"]}
        operation = "zeta_event_received"
        if source["repository"] != "zeta-scaling-toolkit":
            operation = "system_event_received"
            details.update(source_repository=source["repository"], source_event=source)
        recall.append(event("receipt-" + source["event_id"], "Recall-", operation, details=details))
    result = verify_event_coverage(
        zeta, math, stability, rag, recall, experiment="run", action="attempt",
        require_rag=True, require_forward_samples=True,
    )
    assert result["source_events"] == 6 and result["zeta_model_blocks"] == 1
    assert result["forward_resource_samples"] == 1
    stability[0]["details"]["mathmesh_block"] = "wrong"
    with pytest.raises(ValueError, match="sample every governed forward"):
        verify_event_coverage(zeta, math, stability, rag, recall, experiment="run",
                              action="attempt", require_rag=True, require_forward_samples=True)
    stability[0]["details"]["mathmesh_block"] = "block"
    del stability[0]["details"]["source_event_id"]
    with pytest.raises(ValueError, match="sample every governed forward"):
        verify_event_coverage(zeta, math, stability, rag, recall, experiment="run",
                              action="attempt", require_rag=True, require_forward_samples=True)
    stability[0]["details"]["source_event_id"] = "m"
    with pytest.raises(ValueError, match="Recall"):
        verify_event_coverage(zeta, math, stability, rag, recall[:-1], experiment="run",
                              action="attempt", require_rag=True)
    with pytest.raises(ValueError, match="Recall"):
        verify_event_coverage(zeta, math, stability, rag, recall + [recall[-1]],
                              experiment="run", action="attempt", require_rag=True)


def test_failed_forward_requires_correlated_stability_sample():
    math = [{"event_id": "failed", "experiment_id": "run", "action_id": "attempt",
             "repository": "mathmesh-governor", "operation": "forward_failed",
             "phase": "forward_failed", "block": "block"}]
    stability = [{"event_id": "sample", "experiment_id": "run", "action_id": "attempt",
                  "repository": "System-Stability-Toolkit", "operation": "resource_sample",
                  "details": {"source_event_id": "failed", "mathmesh_block": "block"}}]
    recall = [
        {"event_id": "receipt-" + source["event_id"], "experiment_id": "run",
         "action_id": "attempt", "repository": "Recall-", "operation": "system_event_received",
         "details": {"source_event_id": source["event_id"], "source_operation": source["operation"],
                     "source_repository": source["repository"], "source_event": source}}
        for source in math + stability
    ]
    assert verify_event_coverage(
        [], math, stability, [], recall, experiment="run", action="attempt",
        require_rag=False, require_forward_samples=True,
    )["forward_resource_samples"] == 1
    del stability[0]["details"]["source_event_id"]
    with pytest.raises(ValueError, match="sample every governed forward"):
        verify_event_coverage([], math, stability, [], recall, experiment="run",
                              action="attempt", require_rag=False, require_forward_samples=True)
