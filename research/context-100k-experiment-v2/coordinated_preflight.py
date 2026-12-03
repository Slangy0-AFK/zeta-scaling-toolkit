"""Fail-closed admission and budget preflight for a saved 200K experiment."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import secrets
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from run_experiment import (
    CONFIG_SHA256,
    REVISION,
    TOKENIZER_SHA256,
    WEIGHT_SHA256,
    digest,
    token_digest,
)
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer


def is_loopback(hostname: str) -> bool:
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return hostname == "localhost"


def local_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname or parts.username or parts.password:
        raise ValueError("MathMesh URL must be an unauthenticated local HTTP URL")
    if not is_loopback(parts.hostname) or parts.query or parts.fragment:
        raise ValueError("MathMesh URL must point to a local loopback service")
    return url.rstrip("/")


def post(base: str, path: str, payload: dict, token: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError(f"{path} returned a non-object response")
    return result


def record(path: Path, event: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mathmesh-url", required=True)
    parser.add_argument("--mathmesh-source", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_id or len(args.run_id) > 100:
        raise ValueError("run ID must contain 1-100 characters")
    base = local_url(args.mathmesh_url)
    for name in (
        "MATHMESH_EMAIL",
        "MATHMESH_PASSWORD",
        "DATABASE_URL",
        "HARNESS_SIGNING_SECRET",
    ):
        if not os.environ.get(name):
            raise RuntimeError(f"required environment variable {name} is missing")
    database = urlsplit(os.environ["DATABASE_URL"])
    if database.scheme not in ("postgres", "postgresql") or not database.hostname:
        raise ValueError("DATABASE_URL must be a local PostgreSQL URL")
    if not is_loopback(database.hostname):
        raise ValueError("DATABASE_URL must point to a local loopback service")

    prior = args.prior_run.resolve()
    output = args.output_dir.resolve()
    if output == prior or prior in output.parents or output in prior.parents:
        raise ValueError("preflight output must be separate from the original evidence")
    output.mkdir(parents=True, exist_ok=False)
    journal = output / "events.jsonl"
    record(journal, {"run_id": args.run_id, "phase": "preflight_started"})
    try:
        resources = json.loads((prior / "resource-results.json").read_text(encoding="utf-8"))
        correctness = json.loads((prior / "CORRECTNESS_RESULTS.json").read_text(encoding="utf-8"))
        if (
            resources["status"] != "completed"
            or resources["processed_tokens"] != 200_000
            or resources["final_position"] != 199_999
            or resources["stream_model_forward_calls"] != 200_000
            or correctness["status"] != "all_gates_passed"
        ):
            raise ValueError("the original 200K stream has not completed all required gates")
        snapshot = args.snapshot.resolve()
        for filename, expected in (
            ("model.safetensors", WEIGHT_SHA256),
            ("tokenizer.json", TOKENIZER_SHA256),
            ("config.json", CONFIG_SHA256),
        ):
            if digest(snapshot / filename) != expected:
                raise ValueError(f"pinned snapshot hash mismatch: {filename}")
        ids = load_file(str(prior / "stream.safetensors"), device="cpu")["input_ids"].tolist()
        if len(ids) != 200_000 or token_digest(ids) != resources["stream_sha256"]:
            raise ValueError("saved token stream does not match the completed run")
        checkpoint = prior / "checkpoints" / "position-200000.safetensors"
        with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
            metadata = source.metadata()
        if not metadata or (
            metadata.get("next_position") != "200000"
            or metadata.get("model_forward_calls") != "200000"
            or metadata.get("stream_sha256") != resources["stream_sha256"]
            or metadata.get("model_sha256") != WEIGHT_SHA256
            or metadata.get("model_revision") != REVISION
        ):
            raise ValueError("saved 200K checkpoint provenance does not match the run")
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False
        )
        context = tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if tokenizer.backend_tokenizer.encode(context, add_special_tokens=False).ids != ids:
            raise ValueError("decoded stream does not round-trip to the saved token IDs")
        record(journal, {"run_id": args.run_id, "phase": "baseline_verified", "tokens": len(ids)})

        login = post(
            base,
            "/api/auth/login",
            {
                "email": os.environ["MATHMESH_EMAIL"],
                "password": os.environ["MATHMESH_PASSWORD"],
            },
        )
        token = login["access_token"]
        agent_id = args.run_id
        action = "zeta_retrieval"
        key = "mmk_" + secrets.token_hex(32)
        post(
            base,
            "/api/entities/AgentIdentity/create",
            {
                "agent_id": agent_id,
                "role": "reader",
                "status": "active",
                "allowed_actions": [action],
                "session_nonce": args.run_id,
                "key_hash": hashlib.sha256(key.encode()).hexdigest(),
            },
            token,
        )
        post(
            base,
            "/api/functions/recordAudit",
            {
                "event_type": "GATE_PASS",
                "agent_id": agent_id,
                "session_nonce": args.run_id,
                "gate": "operator-registration",
                "action": action,
                "details": "Operator registered a restricted local evaluation identity.",
            },
            token,
        )
        unauthorized = post(
            base,
            "/api/functions/admissionControl",
            {
                "agentId": agent_id,
                "action": "modify_permissions",
                "sessionNonce": args.run_id,
                "agentKey": key,
            },
            token,
        )
        if unauthorized.get("admitted") is not False:
            raise RuntimeError("MathMesh did not deny an unauthorized action")
        record(
            journal,
            {
                "run_id": args.run_id,
                "phase": "unauthorized_action_denied",
                "halted_at": unauthorized.get("haltedAt"),
            },
        )
        admission = post(
            base,
            "/api/functions/admissionControl",
            {
                "agentId": agent_id,
                "action": action,
                "sessionNonce": args.run_id,
                "agentKey": key,
            },
            token,
        )
        if admission.get("admitted") is not True or admission.get("authenticated") is not True:
            raise RuntimeError("MathMesh did not authenticate and admit the retrieval action")
        record(journal, {"run_id": args.run_id, "phase": "admission_granted"})

        env = os.environ.copy()
        env["MATHMESH_SOURCE"] = str(args.mathmesh_source.resolve())
        bridge = Path(__file__).with_name("mathmesh_budget_bridge.mjs")
        executable = args.mathmesh_source / "node_modules" / ".bin" / "tsx"
        request = {
            "operation": "reserve",
            "agentId": agent_id,
            "runId": args.run_id,
            "action": action,
            "ticket": admission["ticket"],
            "prompt": context,
            "expectedOutputChars": 1024,
        }
        result = subprocess.run(
            [str(executable), str(bridge)],
            input=json.dumps(request),
            text=True,
            capture_output=True,
            check=True,
            env=env,
        )
        budget = json.loads(result.stdout)
        record(
            journal,
            {
                "run_id": args.run_id,
                "phase": "budget_decision",
                "allowed": budget["allowed"],
                "reason": budget["reason"],
                "requested_estimated_tokens": budget["requested"],
                "limit": budget["limit"],
                "accounting": "MathMesh characters/4 estimate; includes full saved 200K context",
            },
        )
        if budget["allowed"]:
            refund = {
                "operation": "refund",
                "agentId": agent_id,
                "runId": args.run_id,
                "action": action,
                "reservationId": budget["reservationId"],
            }
            subprocess.run(
                [str(executable), str(bridge)],
                input=json.dumps(refund),
                text=True,
                capture_output=True,
                check=True,
                env=env,
            )
            raise RuntimeError(
                "budget was allowed, but a full integrated evaluator is not yet available"
            )
        audit = post(base, "/api/functions/verifyAuditChain", {}, token)
        if audit.get("ok") is not True:
            raise RuntimeError("MathMesh audit chain verification failed")
        record(
            journal,
            {
                "run_id": args.run_id,
                "phase": "blocked",
                "reason": "MathMesh rejected the full-context token reservation",
                "audit_chain_verified": True,
            },
        )
        print(json.dumps({"status": "blocked", "run_id": args.run_id, "budget": budget}))
        sys.exit(2)
    except Exception as error:
        record(
            journal,
            {
                "run_id": args.run_id,
                "phase": "error",
                "error_type": type(error).__name__,
                "message": str(error),
            },
        )
        raise


if __name__ == "__main__":
    main()
