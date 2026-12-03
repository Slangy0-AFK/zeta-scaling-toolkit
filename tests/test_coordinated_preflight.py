"""Fail-closed tests for the coordinated 200K admission preflight."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/context-100k-experiment-v2"))
import coordinated_preflight as preflight  # noqa: E402


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost:1234",
        "http://example.com",
        "http://user@localhost",
        "http://localhost/?x=1",
    ],
)
def test_mathmesh_rejects_nonlocal_or_credentialed_urls(url):
    with pytest.raises(ValueError):
        preflight.local_url(url)


def test_rejected_full_context_is_recorded_and_does_not_run_inference(tmp_path, monkeypatch):
    prior = tmp_path / "baseline"
    prior.mkdir()
    (prior / "resource-results.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "processed_tokens": 200_000,
                "final_position": 199_999,
                "stream_model_forward_calls": 200_000,
                "stream_sha256": "stream-hash",
            }
        )
    )
    (prior / "CORRECTNESS_RESULTS.json").write_text('{"status":"all_gates_passed"}')
    for name in ("MATHMESH_EMAIL", "MATHMESH_PASSWORD", "HARNESS_SIGNING_SECRET"):
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/test")
    monkeypatch.setattr(
        preflight,
        "digest",
        lambda path: {
            "model.safetensors": preflight.WEIGHT_SHA256,
            "tokenizer.json": preflight.TOKENIZER_SHA256,
            "config.json": preflight.CONFIG_SHA256,
        }[path.name],
    )
    ids = list(range(200_000))
    monkeypatch.setattr(
        preflight,
        "load_file",
        lambda *args, **kwargs: {
            "input_ids": SimpleNamespace(tolist=lambda: ids),
        },
    )
    monkeypatch.setattr(preflight, "token_digest", lambda value: "stream-hash")

    class Checkpoint:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def metadata(self):
            return {
                "next_position": "200000",
                "model_forward_calls": "200000",
                "stream_sha256": "stream-hash",
                "model_sha256": preflight.WEIGHT_SHA256,
                "model_revision": preflight.REVISION,
            }

    monkeypatch.setattr(preflight, "safe_open", lambda *args, **kwargs: Checkpoint())
    tokenizer = SimpleNamespace(
        decode=lambda *args, **kwargs: "complete context",
        backend_tokenizer=SimpleNamespace(
            encode=lambda *args, **kwargs: SimpleNamespace(ids=ids),
        ),
    )
    monkeypatch.setattr(
        preflight.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer
    )

    def post(base, path, payload, token=None):
        if path.endswith("/login"):
            return {"access_token": "test-token"}
        if path.endswith("/admissionControl"):
            return (
                {"admitted": False, "haltedAt": "Tool Gate"}
                if payload["action"] == "modify_permissions"
                else {"admitted": True, "authenticated": True, "ticket": "test-ticket"}
            )
        if path.endswith("/verifyAuditChain"):
            return {"ok": True}
        return {}

    monkeypatch.setattr(preflight, "post", post)

    def reserve(command, *, input, **kwargs):
        request = json.loads(input)
        assert request["operation"] == "reserve"
        assert request["prompt"] == "complete context"
        return SimpleNamespace(
            stdout=json.dumps(
                {
                    "allowed": False,
                    "reason": "over budget",
                    "requested": 200_000,
                    "limit": 6_000,
                }
            )
        )

    monkeypatch.setattr(preflight.subprocess, "run", reserve)
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coordinated_preflight.py",
            "--prior-run",
            str(prior),
            "--snapshot",
            str(tmp_path),
            "--output-dir",
            str(output),
            "--run-id",
            "test-run",
            "--mathmesh-url",
            "http://127.0.0.1:1234",
            "--mathmesh-source",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as error:
        preflight.main()
    assert error.value.code == 2
    records = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert records[-1]["phase"] == "blocked"
    assert records[-1]["audit_chain_verified"] is True
    assert records[-2]["requested_estimated_tokens"] == 200_000
