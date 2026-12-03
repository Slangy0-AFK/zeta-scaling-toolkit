"""Reconcile a governed-forward journal against a live MathMesh snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from governed_forward import ACTION

DENIAL_EVENTS = {
    "Base 60": "LOOP_BREAKER_TRIPPED",
    "Rate Limit": "RATE_LIMIT_EXCEEDED",
    "Token Budget": "TOKEN_BUDGET_EXCEEDED",
    "Tool Gate": "TOOL_GATE_DENIED",
    "Identity": "IDENTITY_DENIED",
    "Kill Switch": "ADMISSION_DENIED",
}


def snapshot_rag_database(
    source: Path, destination: Path, *, stream_id: str, token_count: int,
    token_sha256: str, manifest_sha256: str,
) -> None:
    source = source.resolve(strict=True)
    if not source.is_file() or source == destination.resolve():
        raise ValueError("RAG snapshot requires a separate existing database")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"RAG snapshot already exists: {destination}")
    descriptor, temporary = tempfile.mkstemp(prefix=".rag-snapshot-", dir=destination.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
            with closing(sqlite3.connect(temporary_path)) as snapshot:
                db.backup(snapshot)
                if snapshot.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("RAG database snapshot failed integrity check")
                streams = snapshot.execute(
                    "SELECT stream_id, token_count, token_sha256, manifest_sha256 FROM streams"
                ).fetchall()
                if streams != [(stream_id, token_count, token_sha256, manifest_sha256)]:
                    raise ValueError("RAG snapshot does not contain exactly the expected stream")
                rows = snapshot.execute(
                    "SELECT chunk_index, token_start, token_end, token_ids, text "
                    "FROM stream_chunks WHERE stream_id = ? ORDER BY chunk_index", (stream_id,)
                ).fetchall()
                chunks, tokens = [], []
                for index, (chunk_index, start, end, encoded, text) in enumerate(rows):
                    ids = json.loads(encoded)
                    if (
                        chunk_index != index or start != len(tokens) or not isinstance(ids, list)
                        or any(type(value) is not int or value < 0 for value in ids)
                        or end != start + len(ids) or end <= start or not isinstance(text, str)
                    ):
                        raise ValueError("RAG snapshot stream chunks are invalid")
                    tokens.extend(ids)
                    chunks.append({"token_start": start, "token_end": end,
                                   "token_ids": ids, "text": text})
                token_hash = hashlib.sha256(
                    json.dumps(tokens, separators=(",", ":")).encode()
                ).hexdigest()
                manifest_hash = hashlib.sha256(
                    json.dumps(chunks, ensure_ascii=False, separators=(",", ":")).encode()
                ).hexdigest()
                search = snapshot.execute(
                    "SELECT text FROM stream_search_index WHERE stream_id = ?", (stream_id,)
                ).fetchall()
                if (
                    len(tokens) != token_count or token_hash != token_sha256
                    or manifest_hash != manifest_sha256
                    or search != [("".join(chunk["text"] for chunk in chunks),)]
                ):
                    raise ValueError("RAG snapshot contents do not match the stream manifest")
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(temporary_path, destination)
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary_path.unlink(missing_ok=True)


def _evidence_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError("evidence directory contains a symbolic link")
        if path.is_dir():
            continue
        if not path.is_file() or any(char in relative for char in "\r\n\\"):
            raise ValueError("evidence directory contains an unsupported file")
        if relative not in ("SHA256SUMS", ".runner.lock"):
            files.append(path)
    if not files:
        raise ValueError("evidence directory is empty")
    return sorted(files)


def verify_evidence_index(root: Path) -> None:
    root = root.resolve(strict=True)
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    recorded = {}
    for line in lines:
        digest, separator, relative = line.partition("  ")
        if (
            separator != "  " or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
            or not relative or relative in recorded
        ):
            raise ValueError("invalid or duplicate SHA-256 index entry")
        recorded[relative] = digest
    files = _evidence_files(root)
    if set(recorded) != {path.relative_to(root).as_posix() for path in files}:
        raise ValueError("SHA-256 index does not cover exactly the evidence files")
    for path in files:
        relative = path.relative_to(root).as_posix()
        if evidence_prefix_hash(root, relative, path.stat().st_size) != recorded[relative]:
            raise ValueError(f"evidence SHA-256 mismatch: {relative}")


def write_evidence_index(root: Path) -> None:
    root = root.resolve(strict=True)
    index = root / "SHA256SUMS"
    if index.exists():
        raise FileExistsError(f"evidence index already exists: {index}")
    files = _evidence_files(root)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=".sha256-", dir=root, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for path in files:
                relative = path.relative_to(root).as_posix()
                digest = evidence_prefix_hash(root, relative, path.stat().st_size)
                stream.write(f"{digest}  {relative}\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, index)
    finally:
        temporary.unlink(missing_ok=True)
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    verify_evidence_index(root)


def evidence_prefix_hash(root: Path, relative: str, length: int) -> str:
    root = root.resolve()
    if not relative or Path(relative).is_absolute() or type(length) is not int or length < 0:
        raise ValueError("invalid evidence prefix path or length")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("evidence prefix path is missing or outside the output directory")
    hasher = hashlib.sha256()
    remaining = length
    with path.open("rb") as stream:
        while remaining:
            data = stream.read(min(1024 * 1024, remaining))
            if not data:
                raise ValueError("evidence prefix is truncated")
            hasher.update(data)
            remaining -= len(data)
    return hasher.hexdigest()


def verify_evidence_prefixes(root: Path, index: object) -> None:
    if not isinstance(index, dict) or not index:
        raise ValueError("checkpoint evidence prefix index is missing")
    for relative, item in index.items():
        if (
            not isinstance(relative, str) or not isinstance(item, dict)
            or type(item.get("bytes")) is not int or not isinstance(item.get("sha256"), str)
        ):
            raise ValueError("checkpoint evidence prefix index is invalid")
        if evidence_prefix_hash(root, relative, item["bytes"]) != item["sha256"]:
            raise ValueError("checkpoint evidence prefix SHA-256 mismatch")


def record_evidence_prefixes(root: Path, paths: list[Path]) -> dict[str, dict[str, Any]]:
    root = root.resolve()
    result = {}
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError("checkpoint evidence file is missing or outside the output directory")
        relative = str(resolved.relative_to(root))
        length = resolved.stat().st_size
        result[relative] = {"bytes": length, "sha256": evidence_prefix_hash(root, relative, length)}
    verify_evidence_prefixes(root, result)
    return result


def verify_governance_snapshot(
    events: list[dict[str, Any]], snapshot: dict[str, Any], *, experiment: str, agent: str
) -> dict[str, int]:
    chain = snapshot.get("chain")
    if not isinstance(chain, dict) or chain.get("ok") is not True:
        raise ValueError("the complete MathMesh audit chain is not verified")
    attempts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_events = set()
    for event in events:
        event_id, block, session = event.get("event_id"), event.get("block"), event.get("session")
        base_session = f"{experiment}:{block}"
        phase = event.get("phase")
        valid_session = isinstance(session, str) and (
            (phase in ("scheduled_wait", "scheduled_wait_completed", "scheduled_wait_interrupted")
             and session == base_session)
            or (
                session.startswith(f"{base_session}:")
                and session.removeprefix(f"{base_session}:").isdigit()
            )
        )
        if (
            not isinstance(event_id, str) or not event_id or event_id in seen_events
            or event.get("experiment_id") != experiment or event.get("agent_id") != agent
            or event.get("action") != ACTION or not isinstance(block, str) or not block
            or not valid_session
        ):
            raise ValueError("governance journal has invalid or duplicate event identity")
        seen_events.add(event_id)
        if phase not in (
            "scheduled_wait", "scheduled_wait_completed", "scheduled_wait_interrupted",
            "authentication_refreshed",
        ):
            attempts[session].append(event)

    records = snapshot.get("records")
    if not isinstance(records, list):
        raise ValueError("MathMesh snapshot records are missing")
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        session = record.get("session")
        if (
            not isinstance(session, str) or not session.startswith(f"{experiment}:")
            or record.get("action") != ACTION
            or record.get("entity") not in ("AdmissionTicket", "TokenSpend", "AuditLog")
        ):
            raise ValueError("MathMesh snapshot contains an unexpected record")
        by_session[session].append(record)
    if set(attempts) != set(by_session):
        raise ValueError("journal and authoritative MathMesh sessions differ")
    if not attempts or chain.get("checked", 0) < sum(
        row["entity"] == "AuditLog" for row in records
    ):
        raise ValueError("MathMesh snapshot does not cover the recorded attempts")

    counts = {"attempts": len(attempts), "completed": 0, "failed": 0, "denied": 0}
    for session, steps in attempts.items():
        phases = [step["phase"] for step in steps]
        if not steps or phases[0] != "admission":
            raise ValueError("governance attempt has an incomplete admission")
        admission = steps[0]
        rows = by_session[session]
        tickets = [row for row in rows if row["entity"] == "AdmissionTicket"]
        spends = [row for row in rows if row["entity"] == "TokenSpend"]
        audits = [row for row in rows if row["entity"] == "AuditLog"]
        if any(
            row.get("server_enforced") is not True or not row.get("row_hash")
            for row in audits
        ):
            raise ValueError("MathMesh audit record is not server-enforced and chained")
        audit_types = [row.get("event_type") for row in audits]
        if admission.get("admitted") is False:
            denial = DENIAL_EVENTS.get(admission.get("halted_at"))
            if (
                phases != ["admission"] or denial is None or denial not in audit_types
                or spends or any(row.get("rejected") is not True for row in tickets)
            ):
                raise ValueError("denied admission does not match server records")
            counts["denied"] += 1
            continue
        if (
            admission.get("admitted") is not True or admission.get("authenticated") is not True
            or len(tickets) != 1 or tickets[0].get("consumed") is not True
            or tickets[0].get("rejected") is not False
            or not isinstance(admission.get("ticket_sha256"), str)
            or len(admission["ticket_sha256"]) != 64
            or tickets[0].get("ticket_sha256") != admission.get("ticket_sha256")
            or "ADMISSION_PASS" not in audit_types
        ):
            raise ValueError("admission ticket does not match server records")
        if len(steps) < 2 or phases[1] != "reservation":
            raise ValueError("admitted attempt has no verified reservation")
        reservation = steps[1]
        if reservation.get("allowed") is False:
            if phases != ["admission", "reservation"] or spends or "TOKEN_BUDGET_EXCEEDED" not in audit_types:
                raise ValueError("reservation denial does not match server records")
            counts["denied"] += 1
            continue
        if (
            reservation.get("allowed") is not True or len(spends) != 1
            or spends[0].get("id") != reservation.get("reservation_id")
            or "TOKEN_RESERVED" not in audit_types or "TOKEN_RECONCILED" not in audit_types
            or "TOKEN_REFUNDED" in audit_types
            or phases not in (
                ["admission", "reservation", "forward_started", "settled", "forward_completed"],
                ["admission", "reservation", "forward_started", "settled", "forward_failed"],
            )
        ):
            raise ValueError("forward has incomplete or inconsistent settlement evidence")
        started, settled, terminal, spend = steps[2], steps[3], steps[4], spends[0]
        failed = terminal["phase"] == "forward_failed"
        if (
            settled.get("reservation_id") != spend["id"]
            or settled.get("status") != ("failed" if failed else "completed")
            or spend.get("phase") != "actual" or spend.get("usage_source") != "conservative"
            or spend.get("tokens_total") != settled.get("charged_tokens")
            or not isinstance(spend.get("tokens_in"), int)
            or not isinstance(spend.get("tokens_out"), int)
            or spend["tokens_in"] + spend["tokens_out"] != spend["tokens_total"]
            or spend["tokens_in"] < started.get("logical_input_tokens", 6001)
            or started.get("input_tokens") != admission.get("input_tokens")
            or started.get("logical_input_tokens") != admission.get("logical_input_tokens")
            or started.get("reserved_tokens") != reservation.get("requested")
            or spend["tokens_total"] > reservation.get("requested", 0)
            or (failed and spend["tokens_total"] != reservation.get("requested"))
            or (not failed and spend["tokens_out"] != terminal.get("output_tokens_charged"))
        ):
            raise ValueError("settled MathMesh spend does not match the forward")
        counts["failed" if failed else "completed"] += 1
    return counts


def verify_event_coverage(
    zeta: list[dict[str, Any]], mathmesh: list[dict[str, Any]],
    stability: list[dict[str, Any]], rag: list[dict[str, Any]], recall: list[dict[str, Any]],
    *, experiment: str, action: str, require_rag: bool, require_forward_samples: bool = False,
) -> dict[str, int]:
    sources: dict[str, dict[str, Any]] = {}
    for repository, events in (
        ("zeta-scaling-toolkit", zeta), ("mathmesh-governor", mathmesh),
        ("System-Stability-Toolkit", stability), ("deterministic-rag-governor", rag),
    ):
        for event in events:
            event_id = event.get("event_id")
            if (
                not isinstance(event_id, str) or not event_id or event_id in sources
                or event.get("experiment_id") != experiment or event.get("action_id") != action
                or event.get("repository") != repository or not event.get("operation")
            ):
                raise ValueError("cross-system source event identity is invalid or duplicated")
            sources[event_id] = event
    receipts: dict[str, dict[str, Any]] = {}
    receipt_ids = set()
    for event in recall:
        event_id = event.get("event_id")
        if (
            not isinstance(event_id, str) or not event_id or event_id in receipt_ids
            or event.get("experiment_id") != experiment or event.get("action_id") != action
            or event.get("repository") != "Recall-"
        ):
            raise ValueError("Recall event identity is invalid or duplicated")
        receipt_ids.add(event_id)
        if event.get("operation") not in ("zeta_event_received", "system_event_received"):
            continue
        details = event.get("details")
        if not isinstance(details, dict):
            raise ValueError("Recall receipt is missing source details")
        source_id = details.get("source_event_id")
        if source_id not in sources or source_id in receipts:
            raise ValueError("Recall receipt references a missing or duplicated source")
        source = sources[source_id]
        is_zeta = source["repository"] == "zeta-scaling-toolkit"
        if (
            event["operation"] != ("zeta_event_received" if is_zeta else "system_event_received")
            or details.get("source_operation") != source["operation"]
            or (not is_zeta and (
                details.get("source_repository") != source["repository"]
                or details.get("source_event") != source
            ))
        ):
            raise ValueError("Recall receipt does not match its source event")
        receipts[source_id] = event
    if set(receipts) != set(sources):
        raise ValueError("Recall did not receive every source event")

    zeta_ids = {event["event_id"] for event in zeta}
    monitored = [
        event.get("details", {}).get("source_event_id")
        for event in stability if event.get("operation") == "zeta_event_received"
    ]
    if len(monitored) != len(zeta_ids) or set(monitored) != zeta_ids:
        raise ValueError("System-Stability did not receive every Zeta event exactly once")
    samples = sum(event.get("operation") == "resource_sample" for event in stability)
    if samples == 0:
        raise ValueError("System-Stability did not record resource measurements")
    forwards = {
        event["event_id"]: event for event in mathmesh
        if event.get("phase") in ("forward_completed", "forward_failed")
    }
    forward_samples = [
        event.get("details", {}) for event in stability
        if event.get("operation") == "resource_sample"
        and event.get("details", {}).get("source_event_id") is not None
    ]
    if require_forward_samples:
        sample_ids = [details.get("source_event_id") for details in forward_samples]
        if (
            len(sample_ids) != len(forwards) or set(sample_ids) != set(forwards)
            or any(
                details.get("mathmesh_block") != forwards[details["source_event_id"]].get("block")
                for details in forward_samples if details.get("source_event_id") in forwards
            )
        ):
            raise ValueError("System-Stability did not sample every governed forward exactly once")
    completed = {
        event["block"]: event for event in mathmesh if event.get("phase") == "forward_completed"
    }
    blocks = [
        event for event in zeta if event["operation"] in ("model_forward", "model_block_forward")
    ]
    matched = set()
    for event in blocks:
        details = event.get("details", {})
        block = details.get("mathmesh_block")
        if (
            block not in completed or block in matched
            or details.get("input_tokens") != completed[block].get("input_tokens")
        ):
            raise ValueError("Zeta inference block does not match a completed MathMesh forward")
        matched.add(block)
    if require_rag and not all(
        any(event.get("operation") == operation and event.get("status") == "completed" for event in rag)
        for operation in ("/admin/streams", "/streams/search")
    ):
        raise ValueError("full-stream RAG indexing and retrieval were not both exercised")
    return {
        "source_events": len(sources), "zeta_model_blocks": len(blocks),
        "resource_samples": samples, "forward_resource_samples": len(forward_samples),
        "rag_events": len(rag),
    }
