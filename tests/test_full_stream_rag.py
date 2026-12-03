"""Verify position-blind full-stream retrieval against independent source chunks."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/context-100k-experiment-v2"))
from full_stream_rag import FullStreamRag, json_hash, source_chunks, summarize  # noqa: E402


class CharacterTokenizer:
    def decode(self, ids, **_):
        return "".join(chr(token) for token in ids)

    def encode(self, text, **_):
        return [ord(character) for character in text]


def test_source_chunks_reject_non_roundtripping_tokens():
    class BrokenTokenizer(CharacterTokenizer):
        def encode(self, text, **_):
            return []

    with pytest.raises(ValueError, match="lossless"):
        source_chunks(BrokenTokenizer(), [65, 66], 1)


def test_position_blind_query_and_independent_citation_check(tmp_path):
    source = "The exact value assigned to ABC123 is 9876543210."
    tokens = CharacterTokenizer().encode(source)
    rag = FullStreamRag("http://localhost:38001", "key", "agent", "run", "action", tmp_path / "log")
    calls = []

    def call(endpoint, payload):
        calls.append((endpoint, payload))
        if endpoint == "/admin/agent":
            return {}
        if endpoint == "/admin/streams":
            return {"stream_id": "run", "token_sha256": json_hash(tokens),
                    "manifest_sha256": json_hash(payload["chunks"], ensure_ascii=False)}
        return {"stream_id": "run", "token_sha256": rag.token_hash,
                "manifest_sha256": rag.manifest_hash, "truncated": False,
                "matches": [{"token_start": 0, "token_end": len(tokens), "text": source}]}

    rag.call = call
    rag.index(CharacterTokenizer(), tokens)
    fact = {"identifier": "ABC123", "value": "9876543210", "start": 0, "end": len(tokens)}
    result = rag.evaluate([fact], 12)[0]
    assert result["exact_match"] and not result["citation_failure"]
    summary = summarize([result])
    assert summary["overall"]["accuracy"] == 1
    assert summary["position_ranges"]["beginning"]["exact_matches"] == 1
    query = calls[-1][1]
    assert query["query"] == "ABC123"
    assert "start" not in query and "end" not in query and "expected" not in query

    single_match_call = rag.call

    def repeated(endpoint, payload):
        response = single_match_call(endpoint, payload)
        if endpoint == "/streams/search":
            response["matches"].append(dict(response["matches"][0]))
        return response

    rag.call = repeated
    result = rag.evaluate([fact], 12)[0]
    assert result["exact_match"] and not result["ambiguous"] and not result["citation_failure"]
    rag.call = single_match_call

    fact["value"] = "1111111111"
    result = rag.evaluate([fact], 12)[0]
    assert result["incorrect"] and not result["missing"] and not result["fabricated"]

    fact["value"] = "9876543210"
    original_call = rag.call

    def tampered(endpoint, payload):
        response = original_call(endpoint, payload)
        if endpoint == "/streams/search":
            response["matches"][0]["text"] = source.replace("9876543210", "1111111111")
        return response

    rag.call = tampered
    result = rag.evaluate([fact], 12)[0]
    assert result["incorrect"] and result["fabricated"] and result["citation_failure"]


def test_bad_manifest_cannot_enable_retrieval(tmp_path):
    rag = FullStreamRag("http://localhost:38001", "key", "agent", "run", "action", tmp_path / "log")
    rag.call = lambda endpoint, payload: {} if endpoint == "/admin/agent" else {
        "stream_id": "run", "token_sha256": "wrong", "manifest_sha256": "wrong"
    }
    with pytest.raises(ValueError, match="manifest"):
        rag.index(CharacterTokenizer(), [65])
    with pytest.raises(RuntimeError, match="not indexed"):
        rag.evaluate([], 1)
