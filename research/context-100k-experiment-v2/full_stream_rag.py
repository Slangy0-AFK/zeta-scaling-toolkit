"""Index a token stream and independently verify extractive RAG citations."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.request import Request, urlopen

from coordinated_preflight import local_url, record


def json_hash(value: object, *, ensure_ascii: bool = True) -> str:
    data = json.dumps(value, ensure_ascii=ensure_ascii, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def source_chunks(tokenizer, tokens: list[int], chunk_size: int = 128) -> list[dict]:
    if not tokens or chunk_size <= 0:
        raise ValueError("a nonempty stream and positive chunk size are required")
    chunks = []
    start = 0
    while start < len(tokens):
        preferred = min(start + chunk_size, len(tokens))
        for end in range(preferred, min(len(tokens), preferred + chunk_size) + 1):
            part = tokens[start:end]
            text = tokenizer.decode(part, clean_up_tokenization_spaces=False)
            if tokenizer.encode(text, add_special_tokens=False) == part:
                chunks.append({"token_start": start, "token_end": end,
                               "token_ids": part, "text": text})
                start = end
                break
        else:
            raise ValueError(f"no lossless tokenizer boundary after position {start}")
    return chunks


def summarize(results: list[dict]) -> dict:
    def counts(rows: list[dict]) -> dict:
        total = len(rows)
        exact = sum(row["exact_match"] for row in rows)
        citation_failures = sum(row["citation_failure"] for row in rows)
        return {
            "total": total, "exact_matches": exact, "accuracy": exact / total if total else None,
            "missing": sum(row["missing"] for row in rows),
            "incorrect": sum(row["incorrect"] for row in rows),
            "fabricated": sum(row["fabricated"] for row in rows),
            "citation_failures": citation_failures,
            "citation_accuracy": (total - citation_failures) / total if total else None,
        }

    return {
        "overall": counts(results),
        "position_ranges": {
            region: counts([row for row in results if row["position_range"] == region])
            for region in ("beginning", "middle", "end", "intermediate")
        },
    }


class FullStreamRag:
    def __init__(
        self, base: str, operator_key: str, agent: str, experiment: str, action: str,
        journal: Path, consumer: Callable | None = None,
    ) -> None:
        if not operator_key or not agent or not experiment or not action:
            raise ValueError("RAG operator key and identities are required")
        self.base = local_url(base)
        self.operator_key = operator_key
        self.agent = agent
        self.experiment = experiment
        self.action = action
        self.journal = journal
        self.consumer = consumer
        self.chunks: list[dict] = []
        self.token_hash = ""
        self.manifest_hash = ""

    def call(self, endpoint: str, payload: dict) -> dict:
        started = time.perf_counter()
        request = Request(
            self.base + endpoint, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "x-operator-key": self.operator_key},
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise ValueError("RAG response is not an object")
        except Exception as exc:
            self.log(endpoint, "failed", started, error=type(exc).__name__,
                     request_id=payload.get("request_id"))
            raise
        self.log(endpoint, "completed", started, request_id=payload.get("request_id"))
        return result

    def log(self, operation: str, status: str, started: float, **fields: object) -> None:
        event = {
            "event_id": uuid.uuid4().hex, "experiment_id": self.experiment,
            "action_id": self.action, "repository": "deterministic-rag-governor",
            "operation": operation, "status": status,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seconds": time.perf_counter() - started, **fields,
        }
        record(self.journal, event)
        if self.consumer:
            self.consumer(event)

    def index(self, tokenizer, tokens: list[int]) -> None:
        self.chunks, self.token_hash, self.manifest_hash = [], "", ""
        chunks = source_chunks(tokenizer, tokens)
        token_hash = json_hash(tokens)
        manifest_hash = json_hash(chunks, ensure_ascii=False)
        self.call("/admin/agent", {"agent_id": self.agent})
        result = self.call("/admin/streams", {
            "agent_id": self.agent, "request_id": self.experiment + ":ingest",
            "stream_id": self.experiment, "token_count": len(tokens),
            "token_sha256": token_hash, "chunks": chunks,
        })
        if (
            result.get("stream_id") != self.experiment
            or result.get("token_sha256") != token_hash
            or result.get("manifest_sha256") != manifest_hash
        ):
            self.log("index_verification", "failed", time.perf_counter(), reason="manifest")
            raise ValueError("RAG ingest does not match the independent source manifest")
        self.chunks, self.token_hash, self.manifest_hash = chunks, token_hash, manifest_hash

    def evaluate(self, facts: list[dict], seed: int) -> list[dict]:
        if not self.chunks:
            raise RuntimeError("RAG source is not indexed")
        order = list(facts)
        random.Random(seed).shuffle(order)
        results = []
        for fact in order:
            identifier = str(fact["identifier"])
            response = self.call("/streams/search", {
                "agent_id": self.agent, "request_id": self.experiment + ":" + uuid.uuid4().hex,
                "stream_id": self.experiment, "query": identifier,
            })
            if (
                response.get("stream_id") != self.experiment
                or response.get("token_sha256") != self.token_hash
                or response.get("manifest_sha256") != self.manifest_hash
                or response.get("truncated") is not False
                or not isinstance(response.get("matches"), list)
            ):
                self.log("search_verification", "failed", time.perf_counter(), reason="manifest")
                raise ValueError("RAG response failed source manifest verification")
            matches = response["matches"]
            citation = False
            fabricated = False
            integrity_failed = False
            answers = set()
            pattern = r"The exact value assigned to " + re.escape(identifier) + r" is (\d+)\."
            for match in matches:
                start, end = match.get("token_start"), match.get("token_end")
                selected = [
                    chunk for chunk in self.chunks
                    if start is not None and end is not None
                    and start <= chunk["token_start"] and chunk["token_end"] <= end
                ]
                source_text = "".join(chunk["text"] for chunk in selected)
                source_valid = bool(
                    selected and selected[0]["token_start"] == start
                    and selected[-1]["token_end"] == end
                    and source_text == match.get("text")
                )
                integrity_failed |= not source_valid
                found = re.search(pattern, match.get("text", ""))
                if found:
                    answers.add(found.group(1))
                original = re.search(pattern, source_text)
                fabricated |= bool(found and (original is None or original.group(1) != found.group(1)))
                if (
                    source_valid and found
                    and start <= int(fact["start"]) < int(fact["end"]) <= end
                ):
                    citation = True
            ambiguous = len(answers) > 1
            answer = next(iter(answers)) if len(answers) == 1 else None
            expected = str(fact["value"])
            position = int(fact["start"])
            fraction = position / self.chunks[-1]["token_end"]
            if fraction < 0.05:
                region = "beginning"
            elif 0.45 <= fraction < 0.55:
                region = "middle"
            elif fraction >= 0.95:
                region = "end"
            else:
                region = "intermediate"
            results.append({
                "identifier": identifier, "position": position, "position_range": region,
                "expected": expected, "answer": answer, "exact_match": answer == expected,
                "missing": not answers,
                "incorrect": ambiguous or (answer is not None and answer != expected),
                "ambiguous": ambiguous,
                "fabricated": fabricated, "citation_failure": integrity_failed or not citation,
                "matches": matches,
            })
        return results
