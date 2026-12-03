"""Run a pinned SmolLM2 position-extension experiment."""

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import json
import math
import os
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Callable

import torch
import transformers
from compat_adapter import (
    BlockwiseExperimentalPositionAdapter,
    ExperimentalPositionAdapter,
    ZetaLlamaAdapter,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"
WEIGHT_SHA256 = "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e"
TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
CONFIG_SHA256 = "224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee"
DEFAULT_STAGES = (8193, 10000, 16384, 25000, 50000, 65537, 75000, 90000, 100000, 150000)
DEFAULT_FACT_POSITIONS = (128, 2048, 8000, 16000, 25000, 50000, 75000, 90000)
STAGES = DEFAULT_STAGES
FACT_POSITIONS = DEFAULT_FACT_POSITIONS
WINDOW, SINKS, SEED = 64, 64, 20261117
MAX_POSITIONS = 100512
POSITION_EXTENSION_MARGIN = 512
MIN_EXPERIMENT_TOKENS = 65_539
CHECKPOINT_INTERVAL = 2048
CHUNK_SIZE = 64
DEFAULT_BLOCK_SIZE = 175
MAX_BLOCK_SIZE = 512
GOVERNANCE_SEGMENT_LIMIT = 6_000
ATOL, RTOL = 2e-4, 1e-4
ROPE_ATOL = 5e-3
BASELINE_PREFIX_LENGTH = 8064
MAX_GENERATED_TOKENS = 12
BASELINE_PREFILL_TOKENS_PER_SECOND = 9.4631
MIN_200K_STORAGE_MIB = 384
STORAGE_HEADROOM_MIB = 512
STORAGE_STAGING_MIB = 32
DEFAULT_CORPUS = Path.home() / ".cache/zeta-scaling-toolkit/tinyshakespeare.txt"


def configure_experiment(
    target_tokens: int, fact_positions: list[int] | tuple[int, ...] | None = None
) -> None:
    if isinstance(target_tokens, bool) or not isinstance(target_tokens, int):
        raise ValueError("target_tokens must be an integer")
    if target_tokens < MIN_EXPERIMENT_TOKENS:
        raise ValueError(
            f"target_tokens must be at least {MIN_EXPERIMENT_TOKENS} for the position-extension gates"
        )
    selected_positions = tuple(DEFAULT_FACT_POSITIONS if fact_positions is None else fact_positions)
    if not selected_positions or any(
        isinstance(position, bool)
        or not isinstance(position, int)
        or not 0 <= position < target_tokens
        for position in selected_positions
    ):
        raise ValueError("fact positions must be nonempty integers within the target stream")
    if any(left >= right for left, right in zip(selected_positions, selected_positions[1:])):
        raise ValueError("fact positions must be strictly increasing")

    global STAGES, FACT_POSITIONS, MAX_POSITIONS
    STAGES = tuple(stage for stage in DEFAULT_STAGES if stage < target_tokens) + (target_tokens,)
    FACT_POSITIONS = selected_positions
    MAX_POSITIONS = target_tokens + POSITION_EXTENSION_MARGIN


def governance_segment_records(target_tokens: int, processed_tokens: int) -> list[dict[str, object]]:
    if target_tokens < 1 or not 0 <= processed_tokens <= target_tokens:
        raise ValueError("invalid token counts for governance segmentation")
    segments = []
    for index, start in enumerate(range(0, target_tokens, GOVERNANCE_SEGMENT_LIMIT), 1):
        end = min(start + GOVERNANCE_SEGMENT_LIMIT, target_tokens)
        processed = max(0, min(processed_tokens, end) - start)
        segments.append(
            {
                "segment_number": index,
                "start_position": start,
                "end_position_exclusive": end,
                "tokens": end - start,
                "processed_tokens": processed,
                "status": (
                    "completed"
                    if processed_tokens >= end
                    else "partial"
                    if processed
                    else "not_started"
                ),
            }
        )
    return segments


def next_periodic_checkpoint(offset: int, interval: int) -> int:
    if offset < 0 or interval <= 0:
        raise ValueError("checkpoint offset must be nonnegative and interval must be positive")
    return (offset // interval + 1) * interval


def exact_value_match(answer: str, expected: object) -> bool:
    return answer.strip() == str(expected)


def summarize_retrieval(
    facts: list[dict[str, object]],
    retention: list[dict[str, object]],
    *,
    target_tokens: int,
    native_position_limit: int,
) -> dict[str, object]:
    results_by_identifier = {str(result["identifier"]): result for result in retention}
    position_counts = {
        band: {"facts": 0, "attempted": 0, "exact_matches": 0, "accuracy": None}
        for band in ("beginning", "middle", "end")
    }
    long_range = []
    exact_matches = 0
    for fact in facts:
        position = int(fact["start"])
        ratio = position / target_tokens
        band = "beginning" if ratio < 1 / 3 else "middle" if ratio < 2 / 3 else "end"
        counts = position_counts[band]
        counts["facts"] += 1
        result = results_by_identifier.get(str(fact["identifier"]))
        if result is None:
            continue
        counts["attempted"] += 1
        matched = result["exact_match"] is True
        counts["exact_matches"] += int(matched)
        exact_matches += int(matched)
        distance = int(result["distance_from_query_start_tokens"])
        if distance > native_position_limit:
            long_range.append((position, matched))
    for counts in position_counts.values():
        if counts["attempted"]:
            counts["accuracy"] = counts["exact_matches"] / counts["attempted"]
    return {
        "exact_match": {
            "exact_matches": exact_matches,
            "attempted": len(retention),
            "expected_facts": len(facts),
            "accuracy": exact_matches / len(retention) if retention else None,
            "scoring": "decoded answer after strip must equal the stored value",
        },
        "long_range_retrieval": {
            "distance_threshold_tokens": native_position_limit,
            "eligible_attempted_facts": len(
                [
                    fact
                    for fact in facts
                    if int(
                        results_by_identifier.get(str(fact["identifier"]), {}).get(
                            "distance_from_query_start_tokens", 0
                        )
                    )
                    > native_position_limit
                ]
            ),
            "attempted": len(long_range),
            "exact_matches": sum(matched for _, matched in long_range),
            "accuracy": (
                sum(matched for _, matched in long_range) / len(long_range) if long_range else None
            ),
            "fact_positions": [position for position, _ in long_range],
        },
        "position_accuracy": position_counts,
    }


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def token_digest(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()


def source_provenance() -> dict[str, object]:
    repository = Path(__file__).resolve().parents[2]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {
        "source_commit": commit,
        "source_worktree_dirty": bool(status),
        "source_worktree_status": status,
        "source_worktree_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
    }


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def safe_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
        sync_directory(path.parent)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@contextlib.contextmanager
def lock_output_directory(output_dir: Path) -> Generator[None, None, None]:
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    descriptor = os.open(output_dir / ".runner.lock", flags, 0o600)
    with os.fdopen(descriptor, "r+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another runner holds the output directory lock") from exc
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def establish_run_clock(
    path: Path, context: dict[str, object], *, resume: bool, started_at: float,
) -> float:
    if resume:
        if not path.is_file():
            raise FileNotFoundError(f"governed run clock is missing: {path}")
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("context") != context:
            raise ValueError("governed run configuration differs from the original attempt")
        started_at = state.get("started_at")
    else:
        if path.exists():
            raise FileExistsError(f"governed run clock already exists: {path}")
    if (
        isinstance(started_at, bool) or not isinstance(started_at, (int, float))
        or not math.isfinite(started_at) or started_at <= 0 or started_at > time.time()
    ):
        raise ValueError("governed run clock is invalid or in the future")
    if not resume:
        safe_write_json(path, {"context": context, "started_at": started_at})
    return float(started_at)


def build_native_event_sink(
    output_dir: Path,
    experiment_id: str,
    action_id: str,
    facts: list[dict[str, object]],
    stream_sha256: str,
    recall_source: Path,
    stability_source: Path,
    governor=None,
    system_consumers=None,
) -> Callable[[str, dict[str, object]], None]:
    sys.path.insert(0, str(recall_source.resolve()))
    sys.path.insert(0, str(stability_source.resolve()))
    fact_ledger_type = importlib.import_module("deeptrace.fact_ledger").FactLedger
    process_monitor_type = importlib.import_module("monitor").ProcessMonitor
    from zeta_scaling_toolkit.native_events import NativeEventLog

    attempt = output_dir / "attempts" / action_id
    fact_ledger = fact_ledger_type(
        attempt / "recall" / "native_event_log.jsonl", experiment_id, action_id
    )
    if system_consumers is not None:
        system_consumers.append(fact_ledger.ingest_system_event)
    monitor_arguments = (
        attempt / "stability" / "native_event_log.jsonl", experiment_id, action_id
    )
    if governor is not None:
        process_monitor = process_monitor_type(
            *monitor_arguments, consumer=fact_ledger.ingest_system_event
        )
    else:
        process_monitor = process_monitor_type(*monitor_arguments)
    if governor is not None:
        def consume_governor_event(event: dict[str, object]) -> None:
            fact_ledger.ingest_system_event(event)
            if event.get("phase") in ("forward_completed", "forward_failed"):
                process_monitor.sample(
                    source_event_id=event["event_id"], mathmesh_block=event["block"]
                )

        governor.consumer = consume_governor_event
    for fact in facts:
        fact_ledger.preserve(
            identifier=str(fact["identifier"]),
            text=str(fact["text"]),
            source=stream_sha256,
            start=int(fact["start"]),
            end=int(fact["end"]),
        )
    event_log = NativeEventLog(
        attempt / "zeta" / "native_event_log.jsonl",
        experiment_id=experiment_id,
        action_id=action_id,
        parent_action_id=experiment_id,
        consumers=(fact_ledger.ingest, process_monitor.ingest),
    )
    process_monitor.sample()

    def deliver(kind: str, details: dict[str, object]) -> None:
        if governor is not None and kind in ("model_forward", "model_block_forward"):
            details = {
                **details,
                "mathmesh_block": governor.consume_completed_block(int(details["input_tokens"])),
            }
        if kind == "model_block_forward":
            first = int(details["first_position"])
            segment_start = (first // GOVERNANCE_SEGMENT_LIMIT) * GOVERNANCE_SEGMENT_LIMIT
            details = {
                **details,
                "segment_number": first // GOVERNANCE_SEGMENT_LIMIT + 1,
                "segment_start_position": segment_start,
                "segment_end_position_exclusive": segment_start + GOVERNANCE_SEGMENT_LIMIT,
                "governance_request_limit_tokens": GOVERNANCE_SEGMENT_LIMIT,
            }
        event_log(kind, details)
        if kind in (
            "model_forward", "model_block_forward", "checkpoint_saved",
            "experiment_completed", "experiment_failed", "experiment_interrupted",
        ):
            process_monitor.sample()

    return deliver


def available_memory_mib() -> float:
    with Path("/proc/meminfo").open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("MemAvailable is not reported by /proc/meminfo")


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def peak_gpu_memory_mib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) / (1024 * 1024)


def backend_encode(tokenizer, text: str):
    return tokenizer.backend_tokenizer.encode(text, add_special_tokens=False)


def render_chat(tokenizer, messages, *, add_generation_prompt: bool) -> str:
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    return rendered


def find_token_span(offsets, char_start: int, char_end: int) -> tuple[int, int]:
    indices = [
        index
        for index, (start, end) in enumerate(offsets)
        if end > char_start and start < char_end and end > start
    ]
    if not indices:
        raise ValueError(f"no tokenizer tokens overlap character span {char_start}:{char_end}")
    return min(indices), max(indices) + 1


def find_source_offset(tokenizer, source: str, minimum: int, target_tokens: int) -> int:
    low, high = minimum, len(source)
    while low < high:
        middle = (low + high) // 2
        if len(backend_encode(tokenizer, source[:middle]).ids) < target_tokens:
            low = middle + 1
        else:
            high = middle
    while low < len(source) and not source[low].isspace():
        low += 1
    if low >= len(source):
        raise ValueError("the corpus is too short to place every fact")
    return low


def generate_facts(tokenizer, seed: int = SEED) -> list[dict[str, object]]:
    rng = random.Random(seed)
    identifiers = set()
    values = set()
    facts = []
    for index, target in enumerate(FACT_POSITIONS, 1):
        while True:
            identifier = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))
            if identifier not in identifiers:
                identifiers.add(identifier)
                break
        while True:
            value = f"{rng.randrange(10**9, 10**10):010d}"
            if value not in values:
                values.add(value)
                break
        fact_text = (
            f"\n\nArchive record {index:02d}.\n"
            f"Fact identifier: {identifier}.\n"
            f"The exact value assigned to {identifier} is {value}.\n\n"
        )
        facts.append(
            {
                "index": index,
                "identifier": identifier,
                "value": value,
                "target_position": target,
                "text": fact_text,
                "token_count": len(backend_encode(tokenizer, fact_text).ids),
            }
        )
    return facts


def build_stream(
    tokenizer, corpus_path: Path, seed: int = SEED
) -> tuple[list[int], list[dict[str, object]], str]:
    if not corpus_path.is_file():
        raise FileNotFoundError(f"the local corpus is required: {corpus_path}")
    corpus_bytes = corpus_path.read_bytes()
    corpus = corpus_bytes.decode("utf-8")
    facts = generate_facts(tokenizer, seed)
    marker = "ZETA_HEADER_MARKER"
    marker_rendered = render_chat(
        tokenizer, [{"role": "assistant", "content": marker}], add_generation_prompt=False
    )
    marker_start = marker_rendered.index(marker)
    marker_encoding = backend_encode(tokenizer, marker_rendered)
    header_token_count, _ = find_token_span(
        marker_encoding.offsets, marker_start, marker_start + len(marker)
    )
    source_offset = 0
    prior_inserted_tokens = 0
    for fact in facts:
        target_content_tokens = (
            int(fact["target_position"]) - header_token_count - prior_inserted_tokens
        )
        source_offset = find_source_offset(tokenizer, corpus, source_offset, target_content_tokens)
        fact["source_char_offset"] = source_offset
        prior_inserted_tokens += int(fact["token_count"])

    pieces = []
    source_offset = 0
    for fact in facts:
        current_offset = int(fact["source_char_offset"])
        pieces.extend((corpus[source_offset:current_offset], str(fact["text"])))
        source_offset = current_offset
    pieces.append(corpus[source_offset:])
    body = "".join(pieces)
    rendered = render_chat(
        tokenizer, [{"role": "assistant", "content": body}], add_generation_prompt=False
    )
    encoded = backend_encode(tokenizer, rendered)
    if len(encoded.ids) < STAGES[-1]:
        raise ValueError(
            f"tokenized corpus contains only {len(encoded.ids)} tokens; {STAGES[-1]:,} are required"
        )
    stream_ids = encoded.ids[: STAGES[-1]]
    for fact in facts:
        char_start = rendered.index(str(fact["text"]))
        char_end = char_start + len(str(fact["text"]))
        token_start, token_end = find_token_span(encoded.offsets, char_start, char_end)
        if token_end > len(stream_ids):
            raise ValueError(
                f"fact {fact['identifier']} falls beyond the {len(stream_ids):,}-token stream"
            )
        fact["start"] = token_start
        fact["end"] = token_end
        fact["distance_from_stream_end"] = len(stream_ids) - token_end
    if any(facts[index]["start"] >= facts[index + 1]["start"] for index in range(len(facts) - 1)):
        raise AssertionError("fact positions are not strictly increasing")
    return stream_ids, facts, hashlib.sha256(corpus_bytes).hexdigest()


def compare_logits(name: str, actual: torch.Tensor, expected: torch.Tensor) -> dict[str, object]:
    if actual.shape != expected.shape:
        raise ValueError(f"{name}: mismatched logit shapes")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise RuntimeError(f"{name}: non-finite logits")
    delta = (actual - expected).abs()
    out_of_tolerance = int((~torch.isclose(actual, expected, atol=ATOL, rtol=RTOL)).sum())
    return {
        "name": name,
        "shape": list(actual.shape),
        "max_absolute_difference": float(delta.max()),
        "mean_absolute_difference": float(delta.mean()),
        "out_of_tolerance": out_of_tolerance,
        "atol": ATOL,
        "rtol": RTOL,
    }


def run_correctness_gates(model, tokenizer, device: torch.device) -> dict[str, object]:
    text_ids = backend_encode(tokenizer, "A careful observer records a stone arch at dawn.").ids
    if len(text_ids) < 8:
        raise RuntimeError("the pinned tokenizer produced too few parity tokens")
    tokens = torch.tensor([text_ids[:8], text_ids[-8:]], dtype=torch.long, device=device)
    positions = torch.arange(tokens.shape[1], dtype=torch.long, device=device)
    with torch.inference_mode():
        native = model(
            tokens,
            attention_mask=torch.ones_like(tokens),
            position_ids=positions[None, :].expand(tokens.shape[0], -1),
            use_cache=False,
        ).logits
    original = ZetaLlamaAdapter(model)
    actual = original.forward(tokens)
    parity = compare_logits("native prefill versus adapter", actual, native)
    if parity["out_of_tolerance"]:
        raise AssertionError(f"original-range parity failed: {parity}")

    sequential_cache = DynamicCache(config=model.config)
    sequential_outputs = []
    with torch.inference_mode():
        for index in range(tokens.shape[1]):
            output = model(
                tokens[:, index : index + 1],
                attention_mask=torch.ones(
                    (tokens.shape[0], index + 1), dtype=torch.long, device=device
                ),
                position_ids=torch.full(
                    (tokens.shape[0], 1), index, dtype=torch.long, device=device
                ),
                past_key_values=sequential_cache,
                use_cache=True,
            )
            sequential_outputs.append(output.logits)
    sequential = torch.cat(sequential_outputs, dim=1)
    sequential_parity = compare_logits("native sequential versus adapter", actual, sequential)
    if sequential_parity["out_of_tolerance"]:
        raise AssertionError(f"native sequential parity failed: {sequential_parity}")

    full_adapter = ZetaLlamaAdapter(model)
    full_logits = full_adapter.forward(tokens[:1])
    split_adapter = ZetaLlamaAdapter(model)
    split_logits = torch.cat(
        (split_adapter.forward(tokens[:1, :3]), split_adapter.forward(tokens[:1, 3:])), dim=1
    )
    continuation_exact = torch.equal(full_logits, split_logits)
    if not continuation_exact:
        raise AssertionError("incremental continuation differs from one-shot adapter prefill")

    changed = tokens[:1].clone()
    changed[0, -1] = (int(changed[0, -1]) + 1) % model.config.vocab_size
    changed_adapter = ZetaLlamaAdapter(model)
    changed_logits = changed_adapter.forward(changed)
    future_invariant = torch.equal(full_logits[:, :-1], changed_logits[:, :-1])
    if not future_invariant:
        raise AssertionError("changing a future token altered earlier adapter logits")

    bounded_ids = backend_encode(
        tokenizer,
        "The careful observer records a stone arch at dawn while another witness describes "
        "the river, the road, and the distant tower.",
    ).ids
    if len(bounded_ids) < 16:
        raise RuntimeError("the bounded-cache probe needs at least sixteen tokens")
    bounded_tokens = torch.tensor([bounded_ids[:16]], dtype=torch.long, device=device)
    bounded = ExperimentalPositionAdapter(
        model, max_positions=MAX_POSITIONS, window=4, sink_tokens=2
    )
    bounded_logits = bounded.forward(bounded_tokens)
    blockwise = BlockwiseExperimentalPositionAdapter(
        model,
        max_positions=MAX_POSITIONS,
        block_size=8,
        window=4,
        sink_tokens=2,
    )
    blockwise_logits = torch.cat(
        (blockwise.forward(bounded_tokens[:, :8]), blockwise.forward(bounded_tokens[:, 8:])),
        dim=1,
    )
    blockwise_parity = compare_logits(
        "blockwise versus sequential bounded-cache prefill", blockwise_logits, bounded_logits
    )
    if blockwise_parity["out_of_tolerance"]:
        raise AssertionError(f"blockwise cache parity failed: {blockwise_parity}")
    full_short = ZetaLlamaAdapter(model).forward(bounded_tokens)
    query = torch.arange(bounded_tokens.shape[1], device=device)
    key = torch.arange(bounded_tokens.shape[1], device=device)
    visible = (key[None, :] <= query[:, None]) & (
        (key[None, :] < 2) | (key[None, :] >= query[:, None] - 3)
    )
    mask = torch.zeros(
        (1, 1, len(query), len(key)), dtype=torch.float32, device=device
    ).masked_fill(~visible[None, None], torch.finfo(torch.float32).min)
    with torch.inference_mode():
        bounded_native = model(
            bounded_tokens,
            attention_mask=mask,
            position_ids=query[None, :],
            use_cache=False,
            output_attentions=True,
        )
    bounded_parity = compare_logits(
        "bounded adapter versus native dense sink/window mask",
        bounded_logits,
        bounded_native.logits,
    )
    if bounded_parity["out_of_tolerance"]:
        raise AssertionError(f"bounded-cache parity failed: {bounded_parity}")
    attentions = bounded_native.attentions
    if attentions is None or len(attentions) != model.config.num_hidden_layers:
        raise AssertionError("native attention probabilities were not returned")
    max_masked_probability = 0.0
    for probabilities in attentions:
        masked = probabilities.masked_select(~visible[None, None])
        if masked.numel():
            max_masked_probability = max(max_masked_probability, float(masked.abs().max()))
    if max_masked_probability != 0:
        raise AssertionError("masked keys received nonzero native attention probability")
    expected_retained = [0, 1, 12, 13, 14, 15]
    actual_retained = bounded.cache.layers[0].storage.positions.tolist()
    if actual_retained != expected_retained:
        raise AssertionError(f"incorrect sinks/window retention: {actual_retained}")
    cache_shapes = [
        list(layer.storage.keys.shape)
        for layer in bounded.cache.layers
        if layer.storage.keys is not None
    ]
    if len(cache_shapes) != model.config.num_hidden_layers or any(
        shape[0] != 1 or shape[-2] != len(expected_retained) for shape in cache_shapes
    ):
        raise AssertionError("bounded cache batch or sequence dimensions are incorrect")
    difference = float((full_short - bounded_logits).abs().max())
    if difference == 0:
        raise AssertionError("full and bounded cache paths did not exercise different contexts")

    head_dim = model.config.head_dim
    rope_positions = torch.tensor([[0, 8191, 8192, 65536, 100000]], device=device)
    rope_input = torch.linspace(-1, 1, head_dim, device=device).view(1, 1, 1, head_dim)
    rope_input = rope_input.expand(1, 1, len(rope_positions[0]), head_dim)
    cosine, sine = model.model.rotary_emb(rope_input, rope_positions)
    rotated = rope_input * cosine.unsqueeze(1) + torch.cat(
        (-rope_input[..., head_dim // 2 :], rope_input[..., : head_dim // 2]), dim=-1
    ) * sine.unsqueeze(1)
    base = float(model.config.rope_parameters["rope_theta"])
    frequencies = base ** (
        -torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim
    )
    angles = rope_positions.double().unsqueeze(-1) * frequencies
    angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    first, second = rope_input.double().chunk(2, dim=-1)
    independent_rope = (
        rope_input.double() * angles.cos() + torch.cat((-second, first), dim=-1) * angles.sin()
    )
    rope_error = float((rotated.double() - independent_rope).abs().max())
    if not torch.isfinite(rotated).all() or rope_error > ROPE_ATOL:
        raise AssertionError(f"high-position RoPE check failed: max_abs={rope_error}")

    offset = ExperimentalPositionAdapter(
        model,
        max_positions=MAX_POSITIONS,
        window=3,
        initial_position=65_535,
    )
    high_logits = offset.forward(tokens[:1, :4])
    high_layer = offset.cache.layers[0].storage
    if high_layer.next_position != 65_539 or high_layer.positions.tolist() != [
        65_536,
        65_537,
        65_538,
    ]:
        raise AssertionError("high-position offset probe did not advance through position 65,538")
    if not torch.isfinite(high_logits).all():
        raise AssertionError("high-position offset probe returned non-finite logits")

    target_probe_start = STAGES[-1] - 4
    target_probe = ExperimentalPositionAdapter(
        model,
        max_positions=MAX_POSITIONS,
        window=3,
        initial_position=target_probe_start,
    )
    target_probe_logits = target_probe.forward(tokens[:1, :4])
    target_probe_layer = target_probe.cache.layers[0].storage
    if (
        target_probe_layer.next_position != STAGES[-1]
        or target_probe_layer.positions.tolist() != [STAGES[-1] - 3, STAGES[-1] - 2, STAGES[-1] - 1]
        or not torch.isfinite(target_probe_logits).all()
    ):
        raise AssertionError("actual-model probe failed at the requested final position")

    native_limit = int(model.config.max_position_embeddings)
    try:
        ZetaLlamaAdapter(model).forward(
            torch.zeros((1, native_limit + 1), dtype=torch.long, device=device)
        )
    except ValueError as error:
        if "configured position limit" not in str(error):
            raise
    else:
        raise AssertionError("the native adapter did not reject input beyond its configured limit")

    return {
        "status": "preflight_passed",
        "model_and_tokenizer_loading": {
            "status": "passed",
            "revision": REVISION,
            "device": str(device),
            "dtype": str(next(model.parameters()).dtype),
        },
        "original_range_native_adapter_parity": {"status": "passed", **parity},
        "native_sequential_parity": {"status": "passed", **sequential_parity},
        "incremental_cache_continuation": {
            "status": "passed",
            "bit_identical_to_single_prefill": continuation_exact,
        },
        "causal_future_token_invariance": {
            "status": "passed",
            "earlier_logits_bit_identical": future_invariant,
        },
        "full_vs_bounded_cache": {
            "status": "passed",
            "full_vs_bounded_max_abs_difference": difference,
            "bounded_native_reference": bounded_parity,
        },
        "blockwise_prefill": {
            "status": "passed",
            "preflight_tokens": len(bounded_ids[:16]),
            "block_size_tokens": blockwise.block_size,
            "model_forward_calls": blockwise.model_forward_calls,
            "sequential_model_forward_calls": bounded.model_forward_calls,
            "bounded_cache_reference": blockwise_parity,
        },
        "attention_mask_and_eviction": {
            "status": "passed",
            "sink_positions": [0, 1],
            "recent_positions": [12, 13, 14, 15],
            "retained_positions": actual_retained,
            "max_masked_attention_probability": max_masked_probability,
            "batch_and_cache_shapes": cache_shapes,
        },
        "finite_logits_and_cache": {"status": "passed"},
        "high_position_rope": {
            "status": "passed",
            "positions": rope_positions[0].tolist(),
            "max_abs_error_vs_fp64": rope_error,
            "absolute_tolerance": ROPE_ATOL,
        },
        "synthetic_high_position_offset_probe": {
            "status": "passed",
            "history": "empty synthetic offset; not part of the contiguous stream",
            "processed_positions": [65_535, 65_536, 65_537, 65_538],
            "next_position": high_layer.next_position,
            "retained_positions": high_layer.positions.tolist(),
        },
        "native_adapter_limit_check": {
            "status": "confirmed",
            "configured_limit": native_limit,
            "rejected_input_tokens": native_limit + 1,
        },
        "actual_model_target_position_probe": {
            "status": "passed",
            "history": "empty synthetic offset; not part of the contiguous stream",
            "processed_positions": list(range(target_probe_start, STAGES[-1])),
            "next_position": target_probe_layer.next_position,
            "model_forward_calls": target_probe.model_forward_calls,
            "finite_logits": True,
        },
        "contiguous_staged_run_beyond_65537": {"status": "pending"},
        "tolerances": {"logit_atol": ATOL, "logit_rtol": RTOL},
    }


def expected_positions(
    end: int, *, window: int = WINDOW, sink_tokens: int = SINKS
) -> list[int]:
    return list(range(min(end, sink_tokens))) + list(
        range(max(sink_tokens, end - window), end)
    )


def check_cache(adapter: ExperimentalPositionAdapter, end: int) -> None:
    first_storage = adapter.cache.layers[0].storage
    expected = expected_positions(
        end, window=first_storage.window, sink_tokens=first_storage.sink_tokens
    )
    config = adapter.model.config
    for layer in adapter.cache.layers:
        storage = layer.storage
        if storage.next_position != end or storage.positions is None:
            raise AssertionError("cache logical position did not advance correctly")
        if storage.positions.tolist() != expected:
            raise AssertionError("cache retained incorrect absolute positions")
        shape = (adapter.batch_size, config.num_key_value_heads, len(expected), config.head_dim)
        if storage.keys.shape != shape or storage.values.shape != shape:
            raise AssertionError("cache tensor shape changed")
        if not torch.isfinite(storage.keys).all() or not torch.isfinite(storage.values).all():
            raise AssertionError("nonfinite cache values")


def checkpoint_path(output_dir: Path, position: int) -> Path:
    return output_dir / "checkpoints" / f"position-{position:06d}.safetensors"


def save_checkpoint(
    adapter: ExperimentalPositionAdapter,
    path: Path,
    *,
    stream_sha256: str,
    model_sha256: str,
    experiment_id: str | None = None,
    exclusive: bool = False,
) -> None:
    tensors = {}
    for index, layer in enumerate(adapter.cache.layers):
        storage = layer.storage
        if storage.keys is None or storage.values is None or storage.positions is None:
            raise RuntimeError("cannot checkpoint an uninitialized cache")
        tensors[f"layer_{index}_keys"] = storage.keys.detach().cpu().contiguous()
        tensors[f"layer_{index}_values"] = storage.values.detach().cpu().contiguous()
    tensors["positions"] = adapter.cache.layers[0].storage.positions.detach().cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".checkpoint-", delete=False
        ) as stream:
            temp_path = Path(stream.name)
        save_file(
            tensors,
            str(temp_path),
            metadata={
                "next_position": str(adapter.cache.get_seq_length()),
                "stream_sha256": stream_sha256,
                "model_sha256": model_sha256,
                "model_revision": REVISION,
                "model_forward_calls": str(adapter.model_forward_calls),
                "block_size": str(getattr(adapter, "block_size", 1)),
                "window": str(adapter.cache.layers[0].storage.window),
                "sink_tokens": str(adapter.cache.layers[0].storage.sink_tokens),
                **({"experiment_id": experiment_id} if experiment_id else {}),
            },
        )
        with temp_path.open("rb") as checkpoint:
            os.fsync(checkpoint.fileno())
        if exclusive:
            os.link(temp_path, path)
            temp_path.unlink()
        else:
            os.replace(temp_path, path)
        sync_directory(path.parent)
        if adapter.event_sink is not None:
            adapter.emit_event(
                "checkpoint_saved",
                {
                    "path": str(path),
                    "sha256": digest(path),
                    "next_position": adapter.cache.get_seq_length(),
                    "model_forward_calls": adapter.model_forward_calls,
                    "experiment_id": experiment_id,
                },
            )
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def restore_checkpoint(
    adapter: ExperimentalPositionAdapter,
    path: Path,
    *,
    stream_sha256: str,
    model_sha256: str,
    model_forward_calls: int,
    device: torch.device,
    experiment_id: str | None = None,
    expected_sha256: str | None = None,
) -> int:
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or digest(path) != expected_sha256.lower()
    ):
        raise ValueError("checkpoint SHA-256 does not match progress record")
    with safe_open(str(path), framework="pt", device=str(device)) as checkpoint:
        metadata = checkpoint.metadata()
    tensors = load_file(str(path), device=str(device))
    if metadata is None or (
        metadata.get("stream_sha256") != stream_sha256
        or metadata.get("model_sha256") != model_sha256
        or metadata.get("model_revision") != REVISION
    ):
        raise ValueError("checkpoint provenance does not match this experiment")
    if (
        experiment_id is not None
        and metadata.get("experiment_id") is not None
        and metadata["experiment_id"] != experiment_id
    ):
        raise ValueError("checkpoint experiment ID does not match this run")
    end = int(metadata["next_position"])
    if model_forward_calls < 0 or model_forward_calls > end or (
        metadata.get("model_forward_calls") is not None
        and int(metadata["model_forward_calls"]) != model_forward_calls
    ):
        raise ValueError("checkpoint model forward count is inconsistent")
    requested_block_size = getattr(adapter, "block_size", 1)
    if metadata.get("block_size") is not None and int(metadata["block_size"]) != requested_block_size:
        raise ValueError("checkpoint block size differs from the active adapter")
    first_storage = adapter.cache.layers[0].storage
    if (
        metadata.get("window") is not None
        and int(metadata["window"]) != first_storage.window
    ) or (
        metadata.get("sink_tokens") is not None
        and int(metadata["sink_tokens"]) != first_storage.sink_tokens
    ):
        raise ValueError("checkpoint cache configuration differs from the active adapter")
    positions = tensors.pop("positions")
    if positions.tolist() != expected_positions(
        end, window=first_storage.window, sink_tokens=first_storage.sink_tokens
    ):
        raise ValueError("checkpoint retained positions are inconsistent")
    for index, layer in enumerate(adapter.cache.layers):
        storage = layer.storage
        storage.keys = tensors.pop(f"layer_{index}_keys")
        storage.values = tensors.pop(f"layer_{index}_values")
        storage.positions = positions.clone()
        storage.next_position = end
        layer.keys, layer.values = storage.keys, storage.values
        layer.is_initialized = True
    adapter.batch_size = 1
    adapter.model_forward_calls = model_forward_calls
    check_cache(adapter, end)
    return end


def append_progress(path: Path, entry: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)


def write_jsonl(path: Path, entries: list[dict[str, object]]) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False
        ) as stream:
            temp_path = Path(stream.name)
            for entry in entries:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def load_progress(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    entries = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid progress record at line {line_number}") from error
    return entries


def verify_governance_evidence(governor, output_dir: Path) -> dict[str, object]:
    from governed_forward import ACTION
    from governed_recovery import verify_governance_snapshot

    snapshot = governor.budget({
        "operation": "snapshot", "agentId": governor.agent, "action": ACTION,
        "runId": governor.session,
    })
    path = output_dir / "mathmesh-audit-snapshot.json"
    safe_write_json(path, snapshot)
    counts = verify_governance_snapshot(
        load_progress(governor.journal), snapshot,
        experiment=governor.session, agent=governor.agent,
    )
    return {
        "status": "verified", "counts": counts, "snapshot": str(path),
        "snapshot_sha256": digest(path), "chain_checked": snapshot["chain"]["checked"],
    }


def verify_cross_system_evidence(
    output_dir: Path, experiment_id: str, attempt_id: str, *, require_rag: bool,
    require_forward_samples: bool = False,
) -> dict[str, object]:
    from governed_recovery import verify_event_coverage

    attempt = output_dir / "attempts" / attempt_id
    paths = [
        attempt / "zeta" / "native_event_log.jsonl",
        output_dir / "mathmesh-forward-events.jsonl",
        attempt / "stability" / "native_event_log.jsonl",
        attempt / "recall" / "native_event_log.jsonl",
    ]
    rag_path = output_dir / "rag-events.jsonl"
    if require_rag and not rag_path.is_file():
        raise FileNotFoundError(f"cross-system event evidence is missing: {rag_path}")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"cross-system event evidence is missing: {path}")
    zeta, all_mathmesh, stability, recall = (load_progress(path) for path in paths[:4])
    mathmesh = [event for event in all_mathmesh if event.get("action_id") == attempt_id]
    rag = [event for event in load_progress(rag_path) if event.get("action_id") == attempt_id]
    counts = verify_event_coverage(
        zeta, mathmesh, stability, rag, recall, experiment=experiment_id,
        action=attempt_id, require_rag=require_rag,
        require_forward_samples=require_forward_samples,
    )
    return {"status": "verified", "counts": counts}


def summarize_governed_prefill(
    zeta: list[dict[str, object]], mathmesh: list[dict[str, object]],
    processed_tokens: int, prefill_seconds: float, *, allow_replays: bool = False,
) -> dict[str, float]:
    blocks: dict[str, int] = {}
    intervals: list[tuple[int, int]] = []
    for event in zeta:
        if event.get("operation") != "model_block_forward":
            continue
        details = event.get("details")
        if not isinstance(details, dict):
            raise ValueError("Zeta block timing lacks details")
        block, tokens = details.get("mathmesh_block"), details.get("input_tokens")
        if not isinstance(block, str) or not block or block in blocks or type(tokens) is not int or tokens <= 0:
            raise ValueError("Zeta block timing has invalid block identity or token count")
        first, last = details.get("first_position"), details.get("last_position")
        if (
            type(first) is not int or type(last) is not int or first < 0
            or last >= processed_tokens or last - first + 1 != tokens
        ):
            raise ValueError("Zeta block timing has invalid stream positions")
        blocks[block] = tokens
        intervals.append((first, last + 1))
    physical_tokens = sum(blocks.values())
    if not blocks or physical_tokens < processed_tokens or (
        physical_tokens != processed_tokens and not allow_replays
    ):
        raise ValueError("Zeta timing blocks do not cover the processed stream")
    covered = 0
    for first, end in sorted(intervals):
        if first > covered:
            raise ValueError("Zeta timing blocks leave a gap in the processed stream")
        covered = max(covered, end)
    if covered != processed_tokens:
        raise ValueError("Zeta timing blocks do not cover the processed stream")
    completed: dict[str, float] = {}
    waits: dict[tuple[object, object, object], int] = {}
    wait_seconds = 0.0
    for event in mathmesh:
        block = event.get("block")
        phase = event.get("phase")
        stream_wait = (
            event.get("workload") == "stream_prefill"
            and phase in ("scheduled_wait", "scheduled_wait_completed", "scheduled_wait_interrupted")
        )
        if block not in blocks and not stream_wait:
            continue
        if phase == "forward_completed":
            elapsed = event.get("inference_seconds")
            if (
                block in completed or event.get("input_tokens") != blocks[block]
                or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed) or elapsed <= 0
            ):
                raise ValueError("MathMesh forward timing is missing or inconsistent")
            completed[block] = float(elapsed)
        elif phase in ("scheduled_wait", "scheduled_wait_completed", "scheduled_wait_interrupted"):
            key = (block, event.get("session"), event.get("reason"))
            if phase == "scheduled_wait":
                waits[key] = waits.get(key, 0) + 1
            else:
                elapsed = event.get("elapsed_seconds")
                if (
                    waits.get(key, 0) <= 0 or not isinstance(elapsed, (int, float))
                    or not math.isfinite(elapsed) or elapsed < 0
                ):
                    raise ValueError("MathMesh wait timing is missing or inconsistent")
                waits[key] -= 1
                wait_seconds += elapsed
    if set(completed) != set(blocks) or any(waits.values()):
        raise ValueError("MathMesh forward or wait timing is incomplete")
    model_seconds = sum(completed.values())
    active_seconds = prefill_seconds - wait_seconds
    if (
        not math.isfinite(prefill_seconds) or active_seconds <= 0
        or model_seconds > active_seconds + 1e-6
    ):
        raise ValueError("governed prefill duration is invalid")
    return {
        "model_forward_seconds": model_seconds,
        "model_forward_tokens_per_second": processed_tokens / model_seconds,
        "scheduler_wait_seconds": wait_seconds,
        "prefill_excluding_scheduler_wait_seconds": active_seconds,
        "prefill_excluding_scheduler_wait_tokens_per_second": processed_tokens / active_seconds,
        "stream_tokens_processed_including_replays": physical_tokens,
    }


def verify_checkpoint_history(
    entries: list[dict[str, object]], output_dir: Path, experiment_id: str, stream_sha256: str
) -> None:
    if not entries:
        raise ValueError("governed recovery requires a durable checkpoint")
    output_dir = output_dir.resolve()
    logs = [
        load_progress(path)
        for path in (output_dir / "attempts").glob("*/zeta/native_event_log.jsonl")
    ]
    previous_position = previous_calls = 0
    for entry in entries:
        position = entry.get("processed_tokens")
        calls = entry.get("model_forward_calls")
        relative = entry.get("checkpoint")
        recorded_hash = entry.get("checkpoint_sha256")
        if (
            entry.get("experiment_id") != experiment_id
            or entry.get("stream_sha256") != stream_sha256
            or not isinstance(position, int) or position <= previous_position
            or not isinstance(calls, int) or not previous_calls < calls <= position
            or entry.get("first_position") != 0 or entry.get("last_position") != position - 1
            or not isinstance(relative, str) or Path(relative).is_absolute()
            or not isinstance(recorded_hash, str) or len(recorded_hash) != 64
        ):
            raise ValueError("governed checkpoint progress record is invalid")
        path = (output_dir / relative).resolve()
        if not path.is_relative_to(output_dir) or digest(path) != recorded_hash:
            raise ValueError("governed checkpoint path or SHA-256 is invalid")
        matches = []
        for log in logs:
            for index, event in enumerate(log):
                details = event.get("details")
                if (
                    event.get("operation") == "checkpoint_saved"
                    and event.get("experiment_id") == experiment_id
                    and isinstance(details, dict)
                    and details.get("sha256") == recorded_hash
                    and details.get("next_position") == position
                    and details.get("model_forward_calls") == calls
                    and details.get("path") == str(path)
                ):
                    blocks = [
                        previous for previous in log[:index]
                        if previous.get("operation") == "model_block_forward"
                    ]
                    if blocks:
                        last_details = blocks[-1].get("details")
                        if (
                            isinstance(last_details, dict)
                            and last_details.get("last_position") == position - 1
                            and last_details.get("model_forward_calls") == calls
                        ):
                            matches.append(event)
        if len(matches) != 1:
            raise ValueError("checkpoint lacks a unique matching Zeta block and save event")
        previous_position, previous_calls = position, calls
    valid_checkpoints = {
        (entry["processed_tokens"], entry["checkpoint_sha256"], entry["model_forward_calls"])
        for entry in entries
    }
    blocks_seen = set()
    for log in logs:
        position = calls = 0
        recovered = False
        for event in log:
            operation = event.get("operation")
            details = event.get("details")
            if operation == "checkpoint_recovered":
                if recovered or position or not isinstance(details, dict):
                    raise ValueError("checkpoint recovery event is out of order")
                key = (
                    details.get("next_position"), details.get("sha256"),
                    details.get("model_forward_calls"),
                )
                if key not in valid_checkpoints:
                    raise ValueError("checkpoint recovery event does not match progress history")
                position, calls = int(key[0]), int(key[2])
                recovered = True
            elif operation == "model_block_forward":
                if not isinstance(details, dict):
                    raise ValueError("Zeta block event lacks details")
                count, block = details.get("input_tokens"), details.get("mathmesh_block")
                if (
                    not isinstance(count, int) or count <= 0
                    or not isinstance(block, str) or not block or block in blocks_seen
                    or details.get("first_position") != position
                    or details.get("last_position") != position + count - 1
                    or details.get("model_forward_calls") != calls + 1
                ):
                    raise ValueError("Zeta block history is not contiguous or uniquely governed")
                blocks_seen.add(block)
                position += count
                calls += 1


def verify_attempt_evidence(
    output_dir: Path, experiment_id: str, action_id: str,
    journal: list[dict[str, object]], *, require_rag: bool,
) -> dict[str, object]:
    attempts_root = output_dir / "attempts"
    events = [
        event for event in journal if event.get("action_id") == action_id
        and event.get("phase") == "forward_completed"
        and event.get("workload") == "stream_prefill"
    ]
    zeta = load_progress(attempts_root / action_id / "zeta" / "native_event_log.jsonl")
    zeta_blocks = {
        event.get("details", {}).get("mathmesh_block")
        for event in zeta if event.get("operation") == "model_block_forward"
    }
    completed_blocks = {event.get("block") for event in events}
    if (
        None in zeta_blocks or len(events) != len(completed_blocks)
        or zeta_blocks != completed_blocks
    ):
        raise ValueError("stream forwards lack complete Zeta and MathMesh evidence")
    return verify_cross_system_evidence(
        output_dir, experiment_id, action_id, require_rag=require_rag,
        require_forward_samples=True,
    )


def verify_all_attempt_evidence(
    governor, output_dir: Path, experiment_id: str, attempt_id: str, *, require_rag: bool
) -> dict[str, object]:
    root = output_dir / "attempts"
    children = list(root.iterdir())
    if any(path.is_symlink() for path in children):
        raise ValueError("attempt directories must not be symbolic links")
    attempts = {path.name for path in children if path.is_dir()}
    journal = load_progress(governor.journal)
    if attempt_id not in attempts or {event.get("action_id") for event in journal} != attempts:
        raise ValueError("governed journal and attempt directories differ")
    rag_attempts = {
        event.get("action_id") for event in load_progress(output_dir / "rag-events.jsonl")
    }
    if not rag_attempts <= attempts:
        raise ValueError("RAG evidence references an unknown attempt")
    results = {
        action: verify_attempt_evidence(
            output_dir, experiment_id, action, journal,
            require_rag=require_rag and action == attempt_id,
        )
        for action in sorted(attempts)
    }
    return {"status": "verified", "counts": results[attempt_id]["counts"], "attempts": results}


def verify_governed_recovery(
    governor, output_dir: Path, experiment_id: str, attempt_id: str,
    entries: list[dict[str, object]], stream_sha256: str,
) -> dict[str, object]:
    from governed_recovery import verify_evidence_prefixes

    verify_checkpoint_history(entries, output_dir, experiment_id, stream_sha256)
    for entry in entries:
        parts = Path(str(entry["checkpoint"])).parts
        if len(parts) != 4 or parts[0] != "attempts" or parts[2] != "checkpoints":
            raise ValueError("governed checkpoint is not stored under its attempt")
        checkpoint_attempt = parts[1]
        required = {
            "mathmesh-forward-events.jsonl", "rag-events.jsonl",
            f"attempts/{checkpoint_attempt}/zeta/native_event_log.jsonl",
            f"attempts/{checkpoint_attempt}/recall/native_event_log.jsonl",
            f"attempts/{checkpoint_attempt}/stability/native_event_log.jsonl",
        }
        if (output_dir / "run-clock.json").exists():
            required.update(("run-clock.json", "prefill-clock.json"))
            clock = json.loads((output_dir / "run-clock.json").read_text(encoding="utf-8"))
            if isinstance(clock, dict) and isinstance(clock.get("context"), dict):
                if clock["context"].get("rag_db"):
                    required.add(f"attempts/{checkpoint_attempt}/rag-preflight.sqlite3")
                if clock["context"].get("reserve_storage_mib"):
                    required.add(".storage-reservation.json")
        prefixes = entry.get("evidence_prefixes")
        if not isinstance(prefixes, dict) or not required <= prefixes.keys():
            raise ValueError("checkpoint is missing required cross-system evidence hashes")
        verify_evidence_prefixes(output_dir, prefixes)
    attempts_root = output_dir / "attempts"
    attempts = {
        path.name for path in attempts_root.iterdir()
        if path.is_dir() and not path.is_symlink()
    }
    if attempt_id not in attempts or any(path.is_symlink() for path in attempts_root.iterdir()):
        raise ValueError("governed recovery has missing or unsafe attempt directories")
    previous = attempts - {attempt_id}
    journal = load_progress(governor.journal)
    journal_attempts = {event.get("action_id") for event in journal}
    if not previous or journal_attempts != previous:
        raise ValueError("governed journal and previous attempt directories differ")
    rag_attempts = {
        event.get("action_id") for event in load_progress(output_dir / "rag-events.jsonl")
    }
    if not rag_attempts <= attempts:
        raise ValueError("RAG evidence references an unknown attempt")
    governance = verify_governance_evidence(
        governor, attempts_root / attempt_id / "mathmesh-recovery"
    )
    coverage = {}
    for previous_attempt in sorted(previous):
        coverage[previous_attempt] = verify_attempt_evidence(
            output_dir, experiment_id, previous_attempt, journal, require_rag=False
        )
    return {"status": "verified", "governance": governance, "attempts": coverage}


def has_completed_results(path: Path) -> bool:
    if not path.exists():
        return False
    results = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(results, dict) or results.get("status") not in (
        "completed",
        "incomplete",
        "failed",
    ):
        raise ValueError("existing resource results have an invalid status")
    if results["status"] != "completed":
        return False
    index_required = results.get("evidence_index_required", False)
    if not isinstance(index_required, bool):
        raise ValueError("existing resource results have an invalid evidence requirement")
    if index_required:
        from governed_recovery import verify_evidence_index

        if not (path.parent / "SHA256SUMS").is_file():
            return False
        verify_evidence_index(path.parent)
    return True


def clone_adapter(source: ExperimentalPositionAdapter) -> ExperimentalPositionAdapter:
    first = source.cache.layers[0].storage
    clone = ExperimentalPositionAdapter(
        source.model,
        max_positions=source.max_positions,
        window=first.window,
        sink_tokens=first.sink_tokens,
    )
    clone.batch_size = source.batch_size
    for src, dst in zip(source.cache.layers, clone.cache.layers):
        dst.storage.next_position = src.storage.next_position
        dst.storage.keys = None if src.storage.keys is None else src.storage.keys.clone()
        dst.storage.values = None if src.storage.values is None else src.storage.values.clone()
        dst.storage.positions = (
            None if src.storage.positions is None else src.storage.positions.clone()
        )
        dst.keys, dst.values = dst.storage.keys, dst.storage.values
        dst.is_initialized = src.is_initialized
    return clone


def question_suffix(tokenizer, question: str) -> tuple[list[int], int]:
    close_ids = backend_encode(tokenizer, "<|im_end|>\n").ids
    rendered = render_chat(
        tokenizer, [{"role": "user", "content": question}], add_generation_prompt=True
    )
    user_start = rendered.rfind("<|im_start|>user\n")
    if user_start < 0:
        raise ValueError("the tokenizer chat template has no user-message marker")
    user_message = rendered[user_start:]
    encoded = backend_encode(tokenizer, user_message)
    question_start = user_message.index(question)
    question_token, _ = find_token_span(
        encoded.offsets, question_start, question_start + len(question)
    )
    return close_ids + encoded.ids, len(close_ids) + question_token


def greedy_answer(model, cache, tokenizer, suffix: list[int], start: int, device: torch.device):
    ids = torch.tensor([suffix], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model(
            ids,
            attention_mask=torch.ones((1, start + len(suffix)), dtype=torch.long, device=device),
            position_ids=torch.arange(start, start + len(suffix), device=device)[None, :],
            past_key_values=cache,
            use_cache=True,
        )
    logits = output.logits[:, -1]
    if not torch.isfinite(logits).all():
        raise RuntimeError("nonfinite logits during query prefill")
    generated = []
    decode_start = time.perf_counter()
    decode_cpu_start = time.process_time()
    for _ in range(MAX_GENERATED_TOKENS):
        token = int(logits.argmax(dim=-1).item())
        generated.append(token)
        if token == tokenizer.eos_token_id:
            break
        next_position = start + len(suffix) + len(generated) - 1
        with torch.inference_mode():
            output = model(
                torch.tensor([[token]], dtype=torch.long, device=device),
                attention_mask=torch.ones((1, next_position + 1), dtype=torch.long, device=device),
                position_ids=torch.tensor([[next_position]], dtype=torch.long, device=device),
                past_key_values=cache,
                use_cache=True,
            )
        logits = output.logits[:, -1]
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite logits during query decoding")
    return generated, time.perf_counter() - decode_start, time.process_time() - decode_cpu_start


def short_fact_control(model, tokenizer, fact: dict[str, object], device: torch.device):
    question = (
        f"What is the exact value assigned to fact identifier {fact['identifier']}? "
        "Reply with only the value."
    )
    messages = [
        {"role": "assistant", "content": str(fact["text"])},
        {"role": "user", "content": question},
    ]
    rendered = render_chat(tokenizer, messages, add_generation_prompt=True)
    ids = backend_encode(tokenizer, rendered).ids
    if len(ids) > int(model.config.max_position_embeddings):
        raise ValueError("short fact control exceeds the native context configuration")
    cache = DynamicCache(config=model.config)
    generated, decode_seconds, decode_cpu = greedy_answer(model, cache, tokenizer, ids, 0, device)
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    exact = exact_value_match(answer, fact["value"])
    return {
        "answer": answer,
        "exact_match": exact,
        "prompt_tokens": len(ids),
        "decode_seconds": decode_seconds,
        "decode_cpu_seconds": decode_cpu,
    }


def run_retention_queries(
    model,
    tokenizer,
    adapter: ExperimentalPositionAdapter,
    facts: list[dict[str, object]],
    stream_length: int,
    device: torch.device,
    *,
    query_seed: int | None = None,
) -> list[dict[str, object]]:
    results = []
    ordered_facts = list(facts)
    if query_seed is not None:
        random.Random(query_seed).shuffle(ordered_facts)
    for fact in ordered_facts:
        question = (
            f"What is the exact value assigned to fact identifier {fact['identifier']}? "
            "Reply with only the value."
        )
        suffix, question_offset = question_suffix(tokenizer, question)
        branch = clone_adapter(adapter)
        query_start = stream_length + question_offset
        query_begin = time.perf_counter()
        query_cpu_begin = time.process_time()
        logits = branch.forward(torch.tensor([suffix], dtype=torch.long, device=device))[:, -1]
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite logits during bounded query prefill")
        generated = []
        decode_begin = time.perf_counter()
        decode_cpu_begin = time.process_time()
        for _ in range(12):
            token = int(logits.argmax(dim=-1).item())
            generated.append(token)
            if token == tokenizer.eos_token_id:
                break
            logits = branch.forward(torch.tensor([[token]], dtype=torch.long, device=device))[:, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("nonfinite logits during bounded query decoding")
        decode_seconds = time.perf_counter() - decode_begin
        decode_cpu = time.process_time() - decode_cpu_begin
        query_seconds = time.perf_counter() - query_begin
        query_cpu = time.process_time() - query_cpu_begin
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        exact = exact_value_match(answer, fact["value"])
        retained = set(branch.cache.layers[0].storage.positions.tolist())
        fact_positions = set(range(int(fact["start"]), int(fact["end"])))
        fully_retained = fact_positions.issubset(retained)
        control = short_fact_control(model, tokenizer, fact, device)
        if exact and not fully_retained:
            interpretation = (
                "correct_after_direct_fact_eviction; indirect persistence or guessing is unresolved"
            )
        elif not exact and fully_retained:
            interpretation = "fact span retained; generation did not return the exact value"
        elif not exact and control["exact_match"]:
            interpretation = (
                "fact evicted; short-prompt control passed, long-range retrieval failed"
            )
        elif not exact:
            interpretation = "fact evicted; short-prompt control also failed"
        else:
            interpretation = "fact retained and exact value returned"
        results.append(
            {
                **fact,
                "question": question,
                "answer": answer,
                "generated_token_ids": generated,
                "exact_match": exact,
                "distance_from_query_start_tokens": query_start - int(fact["end"]),
                "question_start_position": query_start,
                "fact_fully_retained_after_query": fully_retained,
                "retained_fact_positions": sorted(fact_positions & retained),
                "short_prompt_control": control,
                "interpretation": interpretation,
                "query_seconds": query_seconds,
                "query_cpu_seconds": query_cpu,
                "decode_seconds": decode_seconds,
                "decode_cpu_seconds": decode_cpu,
                "final_cache_next_position": branch.cache.get_seq_length(),
                "model_forward_calls": branch.model_forward_calls,
                "finite_logits": True,
            }
        )
        del branch
    return results


def clone_dynamic_cache(source: DynamicCache, config) -> DynamicCache:
    clone = DynamicCache(config=config)
    for src, dst in zip(source.layers, clone.layers):
        if src.keys is None or src.values is None:
            raise RuntimeError("native baseline cache is incomplete")
        dst.keys = src.keys.clone()
        dst.values = src.values.clone()
        dst.is_initialized = True
    return clone


def run_native_baseline(
    model,
    tokenizer,
    stream_ids: list[int],
    facts: list[dict[str, object]],
    device: torch.device,
    *,
    governed: bool = False,
) -> list[dict[str, object]]:
    prefix_length = min(BASELINE_PREFIX_LENGTH, len(stream_ids))
    if governed:
        from governed_forward import OUTPUT_RESERVATION_TOKENS

        suffix_lengths = []
        for fact in facts:
            question = (
                f"What is the exact value assigned to fact identifier {fact['identifier']}? "
                "Reply with only the value."
            )
            suffix, _ = question_suffix(tokenizer, question)
            suffix_lengths.append(len(suffix))
        prefix_limit = (
            GOVERNANCE_SEGMENT_LIMIT - OUTPUT_RESERVATION_TOKENS
            - max(suffix_lengths, default=0) - MAX_GENERATED_TOKENS
        )
        if prefix_limit <= 0:
            raise ValueError("native baseline query cannot fit the governed request limit")
        prefix_length = min(prefix_length, prefix_limit)
    cache = DynamicCache(config=model.config)
    offset = 0
    while offset < prefix_length:
        end = min(offset + CHUNK_SIZE, prefix_length)
        chunk = torch.tensor([stream_ids[offset:end]], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = model(
                chunk,
                attention_mask=torch.ones((1, end), dtype=torch.long, device=device),
                position_ids=torch.arange(offset, end, dtype=torch.long, device=device)[None, :],
                past_key_values=cache,
                use_cache=True,
            )
        if not torch.isfinite(output.logits).all():
            raise RuntimeError("native baseline produced nonfinite prefix logits")
        offset = end

    results = []
    for fact in facts:
        if int(fact["end"]) > prefix_length:
            results.append(
                {
                    "identifier": fact["identifier"],
                    "fact_position": fact["start"],
                    "status": "not_in_native_prefix",
                    "native_context_limit": int(model.config.max_position_embeddings),
                    "native_prefix_tokens": prefix_length,
                }
            )
            continue
        question = (
            f"What is the exact value assigned to fact identifier {fact['identifier']}? "
            "Reply with only the value."
        )
        suffix, _ = question_suffix(tokenizer, question)
        total_prompt = prefix_length + len(suffix)
        if total_prompt > int(model.config.max_position_embeddings):
            results.append(
                {
                    "identifier": fact["identifier"],
                    "fact_position": fact["start"],
                    "status": "query_exceeds_native_context_limit",
                    "native_context_limit": int(model.config.max_position_embeddings),
                    "native_prefix_tokens": prefix_length,
                    "query_tokens": len(suffix),
                    "total_prompt_tokens": total_prompt,
                }
            )
            continue
        branch_cache = clone_dynamic_cache(cache, model.config)
        generated, decode_seconds, decode_cpu = greedy_answer(
            model, branch_cache, tokenizer, suffix, prefix_length, device
        )
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        exact = exact_value_match(answer, fact["value"])
        results.append(
            {
                "identifier": fact["identifier"],
                "fact_position": fact["start"],
                "fact_end": fact["end"],
                "distance_from_query_start_tokens": prefix_length + len(suffix) - int(fact["end"]),
                "status": "completed",
                "answer": answer,
                "expected_value": fact["value"],
                "exact_match": exact,
                "native_context_limit": int(model.config.max_position_embeddings),
                "native_prefix_tokens": prefix_length,
                "query_tokens": len(suffix),
                "total_prompt_tokens": total_prompt,
                "precision": str(next(model.parameters()).dtype),
                "device": str(device),
                "decode_seconds": decode_seconds,
                "decode_cpu_seconds": decode_cpu,
            }
        )
        del branch_cache
    if governed:
        for result in results:
            result["governed_context_limited"] = True
    return results


def record_environment(device: torch.device, corpus_path: Path) -> dict[str, object]:
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": __import__("tokenizers").__version__,
        "safetensors": __import__("safetensors").__version__,
        "huggingface_hub": __import__("huggingface_hub").__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "logical_cpu_count": os.cpu_count(),
        "corpus_path": str(corpus_path),
        "available_memory_mib_at_start": available_memory_mib(),
    }


def checkpoint_entry(
    end: int,
    started: float,
    last_checkpoint: float,
    adapter: ExperimentalPositionAdapter,
    device: torch.device,
    stream_sha256: str,
    path: Path,
    *,
    experiment_id: str,
) -> dict[str, object]:
    elapsed = time.perf_counter() - started
    return {
        "experiment_id": experiment_id,
        "processed_tokens": end,
        "first_position": 0,
        "last_position": end - 1,
        "elapsed_seconds": elapsed,
        "interval_seconds": time.perf_counter() - last_checkpoint,
        "tokens_per_second": end / elapsed if elapsed else None,
        "model_forward_calls": adapter.model_forward_calls,
        "peak_rss_mib": peak_rss_mib(),
        "peak_gpu_memory_mib": peak_gpu_memory_mib(device),
        "available_memory_mib": available_memory_mib(),
        "cache_bytes": adapter.cache.storage_bytes(),
        "retained_positions": expected_positions(end),
        "is_requested_stage": end in STAGES,
        "checkpoint": str(path),
        "stream_sha256": stream_sha256,
    }


def write_final_report(
    path: Path,
    status: str,
    processed_tokens: int,
    facts: list[dict[str, object]],
    retention: list[dict[str, object]],
    native: list[dict[str, object]],
    resources: dict[str, object],
) -> None:
    by_position = []
    for fact in facts:
        result = next(
            (entry for entry in retention if entry["identifier"] == fact["identifier"]), None
        )
        by_position.append(
            f"| {fact['start']} | {fact['distance_from_stream_end']} | "
            f"{'yes' if result and result['exact_match'] else 'no' if result else 'not run'} | "
            f"{'yes' if result and result['fact_fully_retained_after_query'] else 'no' if result else 'not run'} |"
        )
    native_completed = [entry for entry in native if entry.get("status") == "completed"]
    target_tokens = int(resources.get("requested_tokens", DEFAULT_STAGES[-1]))
    retrieval_metrics = resources.get("retrieval_metrics", {})
    exact_metrics = retrieval_metrics.get("exact_match", {})
    long_range_metrics = retrieval_metrics.get("long_range_retrieval", {})
    position_metrics = retrieval_metrics.get("position_accuracy", {})
    exact_accuracy = exact_metrics.get("accuracy")
    long_range_accuracy = long_range_metrics.get("accuracy")
    rag_summary = resources.get("rag_retrieval")
    position_rows = [
        f"| {band} | {counts['exact_matches']}/{counts['attempted']} | "
        f"{counts['accuracy'] if counts['accuracy'] is not None else 'not run'} |"
        for band, counts in position_metrics.items()
    ]
    performance = resources.get("governed_performance")
    performance_lines = []
    if isinstance(performance, dict) and "end_to_end_tokens_per_second" in performance:
        performance_lines = [
            "## Governed performance",
            "",
            f"- Zeta prefill excluding scheduler waits: "
            f"{performance['prefill_excluding_scheduler_wait_tokens_per_second']} tokens/second "
            f"({performance['prefill_excluding_wait_baseline_multiple']}x the historical "
            "prefill baseline; measurement scopes differ); "
            f"15x target: {'met' if performance['prefill_15x_target_met'] else 'not met'}.",
            f"- Model-forward-only throughput: {performance['model_forward_tokens_per_second']} "
            f"tokens/second ({performance['model_forward_baseline_multiple']}x the historical "
            "prefill baseline; measurement scopes differ).",
            f"- Fully governed end-to-end throughput: {performance['end_to_end_tokens_per_second']} "
            f"tokens/second ({performance['end_to_end_baseline_multiple']}x the historical "
            "9.4631 tokens/second prefill baseline).",
            f"- Scheduler wait: {performance['scheduler_wait_seconds']} seconds; "
            f"15x governed target: {'met' if performance['governed_15x_target_met'] else 'not met'}.",
            "- End-to-end timing includes runner initialization, loading, admission, settlement, "
            "waits, retrieval and verification; external service startup and report-file writing "
            "are excluded.",
            "",
        ]
    lines = [
        "# Final report",
        "",
        f"**Status: {status}.**",
        "",
        *(
            ["Final evidence is complete only if the `SHA256SUMS` index verifies.", ""]
            if resources.get("evidence_index_required") else []
        ),
        f"Processed {processed_tokens:,} of {target_tokens:,} contiguous tokenizer-produced tokens.",
        f"The {target_tokens:,}-token processing result is separate from useful-context retention.",
        "",
        "## Retrieval accuracy",
        "",
        f"- Exact-match accuracy: {exact_metrics.get('exact_matches', 0)}/"
        f"{exact_metrics.get('attempted', 0)} "
        f"({exact_accuracy if exact_accuracy is not None else 'not run'}).",
        f"- Long-range retrieval (more than "
        f"{long_range_metrics.get('distance_threshold_tokens', 'not recorded')} tokens from query): "
        f"{long_range_metrics.get('exact_matches', 0)}/"
        f"{long_range_metrics.get('attempted', 0)} "
        f"({long_range_accuracy if long_range_accuracy is not None else 'not run'}).",
        "- Position accuracy by stream thirds:",
        "",
        "| Position band | Exact matches / attempted | Accuracy |",
        "|---|---:|---:|",
        *position_rows,
        "",
        "## Deterministic RAG",
        "",
        "The following results are source extraction, not model-generated answers:",
        "",
        "```json",
        json.dumps(rag_summary, indent=2),
        "```",
        "",
        "## Fact retrieval",
        "",
        "| Fact start position | Distance from stream end | Exact match | Entire fact span retained after query |",
        "|---:|---:|:---:|:---:|",
        *by_position,
        "",
        "The values were randomly generated from a recorded deterministic seed. Questions did not contain expected values. "
        "A correct answer after eviction is not sufficient to distinguish indirect persistence from guessing.",
        "",
        "## Native baseline",
        "",
        f"The native model's configured context length is 8,192 tokens. The native prefix run used "
        f"{resources.get('native_prefix_tokens', 'not recorded')} tokens, with query prompts kept within that configured "
        f"limit where possible. It is not a matched {target_tokens:,}-token baseline.",
        f"Completed native fact queries: {len(native_completed)} of {len(native)}.",
        f"The experimental path processes a single {target_tokens:,}-token stream; "
        "the native baseline is only a same-stream prefix.",
        f"The native adapter limit was verified at {resources.get('native_position_limit', 'not recorded')} tokens. "
        f"The experimental adapter limit was {resources.get('experimental_position_limit', 'not recorded')} tokens "
        "using native unscaled RoPE; this is position extrapolation, not native model support.",
        f"Model calls for contiguous stream tokens: "
        f"{resources.get('stream_model_forward_calls', 'not recorded')}.",
        "",
        "## Resources",
        "",
        f"- Total wall time: {resources.get('total_elapsed_seconds', 'not completed')} seconds",
        f"- Stream prefill wall time: {resources.get('prefill_seconds', 'not completed')} seconds",
        f"- Stream throughput: {resources.get('tokens_per_second', 'not completed')} tokens/second",
        f"- Peak resident memory: {resources.get('peak_rss_mib', 'not recorded')} MiB",
        f"- Peak GPU memory: {resources.get('peak_gpu_memory_mib', 'not applicable')} MiB",
        f"- Final bounded KV cache: {resources.get('final_cache_bytes', 'not recorded')} bytes",
        "",
        *performance_lines,
        "## Scientific conclusion",
        "",
        f"No compute or latency savings are claimed: there is no matched native {target_tokens:,} full-history baseline. "
        "Processing tokens, retaining useful information, reducing reprocessed tokens, and reducing compute are distinct claims. "
        "No numeric context-retention pass threshold was supplied, so this report does not assign CONTEXT RETENTION PASS.",
        "",
        "All raw per-stage and per-fact records are retained in `progress.jsonl`, `retention-results.jsonl`, "
        "`native-baseline.jsonl`, and `resource-results.json`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_system_reports(output_dir: Path, resources: dict[str, object]) -> None:
    attempts = output_dir / "attempts"
    specifications = {
        "zeta": (
            "Long-context model processing and checkpointing",
            [output_dir / "stream.safetensors", output_dir / "progress.jsonl",
             output_dir / "resource-results.json", output_dir / "ground-truth.json",
             *attempts.glob("*/zeta/native_event_log.jsonl"),
             *attempts.glob("*/checkpoints/*.safetensors")],
            {"processed_tokens": resources["processed_tokens"],
             "performance": resources["governed_performance"]},
        ),
        "recall": (
            "Event recording and provenance",
            list(attempts.glob("*/recall/native_event_log.jsonl")),
            {"cross_system_verification": resources["cross_system_verification"]},
        ),
        "mathmesh": (
            "Admission, authorization, scheduling, token accounting and settlement",
            [output_dir / "mathmesh-forward-events.jsonl",
             *attempts.glob("*/mathmesh-final/mathmesh-audit-snapshot.json"),
             *attempts.glob("*/mathmesh-recovery/mathmesh-audit-snapshot.json"),
             *attempts.glob("*/checkpoint-audits/*/mathmesh-audit-snapshot.json")],
            {"governance_verification": resources["governance_verification"]},
        ),
        "system-stability": (
            "Event-based resource monitoring",
            list(attempts.glob("*/stability/native_event_log.jsonl")),
            {"peak_rss_mib": resources["peak_rss_mib"],
             "cross_system_verification": resources["cross_system_verification"]},
        ),
        "deterministic-rag": (
            "Full-stream source extraction and citation verification",
            [output_dir / "rag-events.jsonl", output_dir / "rag-retrieval-results.json",
             output_dir / "rag-snapshot.sqlite3", *attempts.glob("*/rag-preflight.sqlite3")],
            {"retrieval": resources["rag_retrieval"]},
        ),
    }
    report_dir = output_dir / "reports"
    report_dir.mkdir(mode=0o700, exist_ok=True)
    for name, (role, paths, measurements) in specifications.items():
        if not paths or any(not path.is_file() or path.is_symlink() for path in paths):
            raise ValueError(f"{name} report is missing required evidence")
        lines = [
            f"# {name} report", "", f"Role: {role}.", "",
            f"Experiment status: {resources['status']}.", "",
            "## Recorded measurements", "", "```json",
            json.dumps(measurements, indent=2), "```", "", "## Evidence SHA-256", "",
        ]
        for path in sorted(paths):
            relative = path.relative_to(output_dir).as_posix()
            lines.append(f"- `{digest(path)}`  [{relative}](../{relative})")
        report = report_dir / f"{name}.md"
        with report.open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    sync_directory(report_dir)


def enforce_launch_guards(target_tokens: int, *, resume: bool, governed: bool) -> None:
    if resume and governed:
        raise ValueError("governed checkpoint recovery is not yet verified; refusing resume")
    if target_tokens >= 200_000:
        raise RuntimeError(
            "200K execution is blocked until full-stream RAG and five-system evaluation "
            "are integrated and verified"
        )


def _main(exit_stack: contextlib.ExitStack) -> None:
    started = time.perf_counter()
    started_at = time.time()
    cpu_started = time.process_time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--target-tokens", type=int, default=100_000)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--checkpoint-interval", type=int, default=CHECKPOINT_INTERVAL)
    parser.add_argument("--fact-positions", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--prepared-series", type=Path)
    parser.add_argument("--prepared-run", type=int)
    parser.add_argument("--max-seconds", type=float, default=43_200)
    parser.add_argument("--min-available-mib", type=float, default=1024)
    parser.add_argument("--experiment-id")
    parser.add_argument("--recall-source", type=Path)
    parser.add_argument("--stability-source", type=Path)
    parser.add_argument("--mathmesh-source", type=Path)
    parser.add_argument("--mathmesh-url")
    parser.add_argument("--mathmesh-agent-id")
    parser.add_argument("--rag-url")
    parser.add_argument("--rag-db", type=Path)
    parser.add_argument("--reserve-storage-mib", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    experiment_id = args.experiment_id or uuid.uuid4().hex
    try:
        canonical_experiment_id = uuid.UUID(experiment_id).hex
    except ValueError as exc:
        raise ValueError("--experiment-id must be a UUID in 32-character hex form") from exc
    if canonical_experiment_id != experiment_id:
        raise ValueError("--experiment-id must use lowercase, 32-character UUID hex form")
    if bool(args.recall_source) != bool(args.stability_source):
        raise ValueError("--recall-source and --stability-source must be provided together")
    if (args.prepared_series is None) != (args.prepared_run is None):
        raise ValueError("--prepared-series and --prepared-run must be provided together")
    if args.prepared_series is not None and (
        args.target_tokens != 200_000 or not 1 <= args.prepared_run <= 5
    ):
        raise ValueError("prepared series require a 200K target and a run number from 1 to 5")
    attempt_id = uuid.uuid4().hex
    configure_experiment(args.target_tokens, args.fact_positions)
    if (
        args.max_seconds <= 0
        or args.min_available_mib < 1024
        or not 1 <= args.block_size <= MAX_BLOCK_SIZE
        or args.checkpoint_interval <= 0
    ):
        raise ValueError("invalid runtime, memory budget, or checkpoint interval")
    mathmesh_options = (args.mathmesh_source, args.mathmesh_url, args.mathmesh_agent_id)
    if any(mathmesh_options) and not all(mathmesh_options):
        raise ValueError("all MathMesh source, URL, and agent ID options are required together")
    if args.target_tokens >= 200_000 and not all(mathmesh_options):
        raise ValueError("200K execution requires per-forward MathMesh governance")
    if args.target_tokens >= 200_000 and not (args.recall_source and args.stability_source):
        raise ValueError("200K execution requires Recall and System-Stability")
    if args.rag_url and not (all(mathmesh_options) and args.recall_source and args.stability_source):
        raise ValueError("RAG integration requires MathMesh, Recall, and System-Stability")
    if args.rag_db and not args.rag_url:
        raise ValueError("--rag-db requires --rag-url")
    if args.target_tokens >= 200_000 and not (args.rag_url and args.rag_db):
        raise ValueError("200K execution requires RAG and its isolated evidence database")
    reserve_storage_mib = (
        args.reserve_storage_mib if args.reserve_storage_mib is not None
        else MIN_200K_STORAGE_MIB if args.target_tokens >= 200_000 else 0
    )
    if reserve_storage_mib < 0 or (
        args.target_tokens >= 200_000 and reserve_storage_mib < MIN_200K_STORAGE_MIB
    ):
        raise ValueError("invalid or insufficient durable storage reservation")
    enforce_launch_guards(
        args.target_tokens, resume=args.resume, governed=all(mathmesh_options)
    )
    provenance = source_provenance()
    snapshot = args.snapshot.resolve()
    output_dir = args.output_dir.resolve()
    if args.rag_db and args.rag_db.resolve().is_relative_to(output_dir):
        raise ValueError("the active RAG database must be outside the evidence directory")
    if args.rag_db and not args.rag_db.is_file():
        raise FileNotFoundError("the active RAG database does not exist")
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.target_tokens >= 200_000 and output_dir.stat().st_mode & 0o077:
        raise ValueError("200K evidence directory must be private")
    if args.rag_db and args.rag_db.stat().st_dev != output_dir.stat().st_dev:
        raise ValueError("RAG database and evidence must use the reserved filesystem")
    exit_stack.enter_context(lock_output_directory(output_dir))
    progress_path = output_dir / "progress.jsonl"
    resource_path = output_dir / "resource-results.json"
    retention_path = output_dir / "retention-results.jsonl"
    native_path = output_dir / "native-baseline.jsonl"
    correctness_path = output_dir / "CORRECTNESS_RESULTS.json"
    stream_path = output_dir / "stream.safetensors"
    ground_truth_path = output_dir / "ground-truth.json"
    generated_paths = (
        progress_path, resource_path, retention_path, native_path, stream_path,
        output_dir / "mathmesh-forward-events.jsonl", ground_truth_path,
        output_dir / "mathmesh-audit-snapshot.json",
        output_dir / "rag-events.jsonl", output_dir / "rag-retrieval-results.json",
        output_dir / "run-clock.json", output_dir / "prefill-clock.json",
        output_dir / "rag-snapshot.sqlite3", output_dir / "SHA256SUMS", output_dir / "reports",
        output_dir / ".storage-reservation", output_dir / ".storage-reservation.json",
    )
    if not args.resume and any(path.exists() for path in generated_paths):
        raise FileExistsError(
            "experiment outputs already exist; use --resume or a new output directory"
        )
    if (
        args.resume
        and not progress_path.exists()
        and not (correctness_path.exists() and stream_path.exists())
    ):
        raise FileNotFoundError("cannot resume without preflight artifacts or progress.jsonl")
    if args.resume and has_completed_results(resource_path):
        print(f"experiment already has final results: {resource_path}", flush=True)
        return
    storage = None
    if reserve_storage_mib:
        from storage_reservation import StorageReservation

        storage = exit_stack.enter_context(StorageReservation(
            output_dir / ".storage-reservation", run_id=experiment_id, resume=args.resume,
            capacity=reserve_storage_mib * 1024 * 1024,
            headroom=STORAGE_HEADROOM_MIB * 1024 * 1024,
            staging=STORAGE_STAGING_MIB * 1024 * 1024,
        ))
    run_started_at = None
    if all(mathmesh_options):
        source_dir = Path(__file__).resolve().parent
        code_files = (
            "run_experiment.py", "compat_adapter.py", "governed_forward.py",
            "governed_recovery.py", "full_stream_rag.py", "mathmesh_budget_bridge.mjs",
            "storage_reservation.py",
        )
        run_started_at = establish_run_clock(
            output_dir / "run-clock.json",
            {
                "experiment_id": experiment_id,
                "target_tokens": args.target_tokens,
                "block_size": args.block_size,
                "checkpoint_interval": args.checkpoint_interval,
                "max_seconds": args.max_seconds,
                "min_available_mib": args.min_available_mib,
                "fact_positions": list(FACT_POSITIONS),
                "seed": args.seed,
                "prepared_series": str(args.prepared_series.resolve()) if args.prepared_series else None,
                "prepared_run": args.prepared_run,
                "snapshot": str(snapshot),
                "corpus": str(args.corpus.resolve()),
                "mathmesh_agent_id": args.mathmesh_agent_id,
                "mathmesh_source": str(args.mathmesh_source.resolve()),
                "recall_source": str(args.recall_source.resolve()) if args.recall_source else None,
                "stability_source": str(args.stability_source.resolve()) if args.stability_source else None,
                "rag_db": str(args.rag_db.resolve()) if args.rag_db else None,
                "reserve_storage_mib": reserve_storage_mib,
                "code_sha256": {name: digest(source_dir / name) for name in code_files},
            },
            resume=args.resume, started_at=started_at,
        )
    for entry in load_progress(progress_path):
        prior_experiment_id = entry.get("experiment_id")
        if prior_experiment_id not in (None, experiment_id):
            raise ValueError("progress log experiment ID does not match this run")
    for filename, expected in (
        ("model.safetensors", WEIGHT_SHA256),
        ("tokenizer.json", TOKENIZER_SHA256),
        ("config.json", CONFIG_SHA256),
    ):
        actual = digest(snapshot / filename)
        if actual != expected:
            raise ValueError(f"{filename} SHA-256 mismatch: {actual}")
    if available_memory_mib() < args.min_available_mib + 2560:
        raise RuntimeError("insufficient available memory to load the model safely")

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    environment = record_environment(device, args.corpus)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    tokenizer_validation = backend_encode(tokenizer, "tokenizer compatibility probe")
    wrapped = render_chat(
        tokenizer,
        [{"role": "assistant", "content": "tokenizer compatibility probe"}],
        add_generation_prompt=False,
    )
    if (
        backend_encode(tokenizer, wrapped).ids
        != tokenizer.apply_chat_template(
            [{"role": "assistant", "content": "tokenizer compatibility probe"}],
            tokenize=True,
            add_generation_prompt=False,
        )["input_ids"]
    ):
        raise RuntimeError("backend tokenization differs from the native chat template")
    if not tokenizer_validation.ids:
        raise RuntimeError("tokenizer compatibility probe returned no tokens")

    model_load_start = time.perf_counter()
    model = (
        AutoModelForCausalLM.from_pretrained(
            snapshot,
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        .to(device)
        .eval()
    )
    model_load_seconds = time.perf_counter() - model_load_start
    governor = None
    if all(mathmesh_options):
        from urllib.parse import urlsplit

        from coordinated_preflight import is_loopback, local_url, post
        from governed_forward import ACTION, GovernedForward, RefreshingAdmission
        from live_coordinated_run import admit, budget

        for name in (
            "MATHMESH_EMAIL", "MATHMESH_PASSWORD", "MATHMESH_AGENT_KEY",
            "DATABASE_URL", "HARNESS_SIGNING_SECRET",
        ):
            if not os.environ.get(name):
                raise RuntimeError(f"required environment variable {name} is missing")
        base = local_url(args.mathmesh_url)
        database = urlsplit(os.environ["DATABASE_URL"])
        if (
            database.scheme not in ("postgres", "postgresql")
            or not database.hostname or not is_loopback(database.hostname)
        ):
            raise ValueError("DATABASE_URL must point to a local PostgreSQL service")
        def log_authentication(session: str) -> None:
            if governor is None:
                raise RuntimeError("MathMesh governor is not initialized")
            block = session.removeprefix(f"{experiment_id}:").split(":", 1)[0]
            governor.log(block, "authentication_refreshed", session=session)

        admission = RefreshingAdmission(
            login=lambda: post(
                base, "/api/auth/login",
                {"email": os.environ["MATHMESH_EMAIL"], "password": os.environ["MATHMESH_PASSWORD"]},
            )["access_token"],
            admit=lambda token, session: admit(base, token, args.mathmesh_agent_id,
                                                os.environ["MATHMESH_AGENT_KEY"], session, ACTION),
            on_refresh=log_authentication,
        )
        governor = GovernedForward(
            agent=args.mathmesh_agent_id,
            session=experiment_id,
            action_id=attempt_id,
            journal=output_dir / "mathmesh-forward-events.jsonl",
            admit=admission,
            budget=lambda payload: budget(args.mathmesh_source, payload),
        )
        original_forward = model.forward
        model.forward = lambda *a, **kw: governor.forward(original_forward, tokenizer, *a, **kw)
    if model.config.model_type != "llama" or int(model.config.max_position_embeddings) != 8192:
        raise RuntimeError("the loaded checkpoint does not match the recorded native Llama context")
    model_sha256 = digest(snapshot / "model.safetensors")
    tokenizer_sha256 = digest(snapshot / "tokenizer.json")
    stream_ids, facts, corpus_sha256 = build_stream(tokenizer, args.corpus, args.seed)
    stream_sha256 = token_digest(stream_ids)
    if len(stream_ids) != STAGES[-1]:
        raise AssertionError(f"constructed stream does not contain exactly {STAGES[-1]:,} tokens")
    if args.prepared_series is not None:
        from prepare_independent_datasets import PreparedRun, verify_prepared_run

        verify_prepared_run(
            args.prepared_series, args.prepared_run,
            PreparedRun(args.seed, list(FACT_POSITIONS), stream_ids, facts, corpus_sha256),
        )
    if not args.resume:
        safe_write_json(
            ground_truth_path,
            {"experiment_id": experiment_id, "seed": args.seed, "stream_sha256": stream_sha256,
             "facts": facts},
        )

    event_sink: Callable[[str, dict[str, object]], None] | None = None
    system_consumers = []
    if governor is not None and args.recall_source and args.stability_source:
        event_sink = build_native_event_sink(
            output_dir,
            experiment_id,
            attempt_id,
            facts,
            stream_sha256,
            args.recall_source,
            args.stability_source,
            governor=governor,
            system_consumers=system_consumers,
        )
    rag = None
    if args.rag_url:
        from full_stream_rag import FullStreamRag

        if not os.environ.get("RAG_OPERATOR_KEY"):
            raise RuntimeError("required environment variable RAG_OPERATOR_KEY is missing")
        rag = FullStreamRag(
            args.rag_url, os.environ["RAG_OPERATOR_KEY"], args.mathmesh_agent_id,
            experiment_id, attempt_id, output_dir / "rag-events.jsonl",
            consumer=system_consumers[0],
        )
        rag.index(tokenizer, stream_ids)
        if args.rag_db is not None:
            from governed_recovery import snapshot_rag_database

            snapshot_rag_database(
                args.rag_db, output_dir / "attempts" / attempt_id / "rag-preflight.sqlite3",
                stream_id=experiment_id, token_count=len(stream_ids),
                token_sha256=rag.token_hash, manifest_sha256=rag.manifest_hash,
            )

    progress_entries = load_progress(progress_path)
    prior_prefill_seconds = 0.0
    last_checkpoint_elapsed = 0.0
    if args.resume:
        correctness = json.loads(correctness_path.read_text(encoding="utf-8"))
        if correctness.get("status") not in ("preflight_passed", "all_gates_passed"):
            raise ValueError("the recorded correctness gates do not permit resumption")
        if correctness.get("stream_sha256") != stream_sha256:
            raise ValueError("the deterministic input stream differs from the recorded run")
        if correctness.get("experiment_id") not in (None, experiment_id):
            raise ValueError("correctness record experiment ID does not match this run")
        if not stream_path.is_file():
            raise FileNotFoundError("the recorded stream token file is missing")
        with safe_open(str(stream_path), framework="pt", device="cpu") as stream_file:
            stream_metadata = stream_file.metadata()
        if (
            stream_metadata is None
            or stream_metadata.get("stream_sha256") != stream_sha256
            or stream_metadata.get("tokenizer_sha256") != tokenizer_sha256
        ):
            raise ValueError("stored stream provenance does not match the current run")
        stored = load_file(str(stream_path), device="cpu")["input_ids"].tolist()
        if stored != stream_ids:
            raise ValueError("stored tokenizer IDs differ from the rebuilt input stream")
        preflight = correctness
    else:
        preflight = run_correctness_gates(model, tokenizer, device)
        preflight.update(
            {
                "model_id": MODEL_ID,
                "model_revision": REVISION,
                "weights_sha256": model_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "stream_sha256": stream_sha256,
                "corpus_sha256": corpus_sha256,
                "experiment_id": experiment_id,
                **provenance,
            }
        )
        safe_write_json(correctness_path, preflight)
        save_file(
            {"input_ids": torch.tensor(stream_ids, dtype=torch.int64)},
            str(stream_path),
            metadata={
                "stream_sha256": stream_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "model_revision": REVISION,
                "token_count": str(len(stream_ids)),
            },
        )
    preflight["experiment_id"] = experiment_id
    safe_write_json(correctness_path, preflight)
    if args.preflight_only:
        print(
            f"preflight status: {preflight['status']}; stream sha256: {stream_sha256}",
            flush=True,
        )
        return
    environment["model_load_seconds"] = model_load_seconds
    environment["model_max_position_embeddings"] = int(model.config.max_position_embeddings)
    environment["model_revision"] = REVISION
    environment["model_sha256"] = model_sha256
    environment["tokenizer_sha256"] = tokenizer_sha256
    environment["corpus_sha256"] = corpus_sha256
    environment["stream_sha256"] = stream_sha256
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if event_sink is None and args.recall_source and args.stability_source:
        event_sink = build_native_event_sink(
            output_dir,
            experiment_id,
            attempt_id,
            facts,
            stream_sha256,
            args.recall_source,
            args.stability_source,
        )
    adapter = BlockwiseExperimentalPositionAdapter(
        model,
        max_positions=MAX_POSITIONS,
        block_size=args.block_size,
        window=WINDOW,
        sink_tokens=SINKS,
        event_sink=event_sink,
    )
    adapter.emit_event(
        "experiment_started",
        {
            "experiment_id": experiment_id,
            "attempt_id": attempt_id,
            "model_id": MODEL_ID,
            "model_revision": REVISION,
            "requested_tokens": STAGES[-1],
            "stream_sha256": stream_sha256,
            "block_size_tokens": args.block_size,
            "checkpoint_interval_tokens": args.checkpoint_interval,
            "governance_request_limit_tokens": GOVERNANCE_SEGMENT_LIMIT,
        },
    )
    if storage is not None:
        adapter.emit_event("storage_reservation_acquired", storage.maintain())
    offset = 0
    resume_offset = 0
    resume_forward_calls = 0
    recovery_verification = None
    previous_checkpoint_time = time.perf_counter()
    if args.resume and progress_entries:
        if governor is not None:
            recovery_verification = verify_governed_recovery(
                governor, output_dir, experiment_id, attempt_id, progress_entries, stream_sha256
            )
        last_entry = progress_entries[-1]
        offset = int(last_entry["processed_tokens"])
        path = Path(str(last_entry["checkpoint"]))
        model_forward_calls = int(last_entry.get("model_forward_calls", offset))
        if model_forward_calls < 0 or model_forward_calls > offset:
            raise ValueError("model forward count is inconsistent with the durable checkpoint")
        if not path.is_absolute():
            path = output_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint is missing: {path}")
        expected_checkpoint_sha256 = last_entry.get("checkpoint_sha256")
        if expected_checkpoint_sha256 is not None and not isinstance(expected_checkpoint_sha256, str):
            raise ValueError("invalid checkpoint SHA-256 in progress record")
        restored = restore_checkpoint(
            adapter,
            path,
            stream_sha256=stream_sha256,
            model_sha256=model_sha256,
            model_forward_calls=model_forward_calls,
            device=device,
            experiment_id=experiment_id,
            expected_sha256=expected_checkpoint_sha256,
        )
        if restored != offset:
            raise ValueError("checkpoint position differs from progress.jsonl")
        resume_offset = restored
        resume_forward_calls = model_forward_calls
        adapter.emit_event(
            "checkpoint_recovered",
            {
                "path": str(path),
                "sha256": digest(path),
                "next_position": restored,
                "model_forward_calls": model_forward_calls,
            },
        )
        prior_prefill_seconds = float(last_entry.get("elapsed_seconds", 0.0))
        last_checkpoint_elapsed = prior_prefill_seconds
    if governor is not None:
        prefill_started_at = establish_run_clock(
            output_dir / "prefill-clock.json",
            {"experiment_id": experiment_id, "phase": "stream_prefill"},
            resume=args.resume, started_at=time.time(),
        )
        prior_prefill_seconds = time.time() - prefill_started_at
        if prior_prefill_seconds < last_checkpoint_elapsed:
            raise RuntimeError("prefill wall clock is behind the latest checkpoint")
    prefill_started = time.perf_counter() - prior_prefill_seconds
    status = "running"
    reason = None
    stage_targets = [stage for stage in STAGES if stage > offset]
    next_stage_index = 0
    next_periodic = next_periodic_checkpoint(offset, args.checkpoint_interval)
    error = None
    if governor is not None:
        governor.workload = "stream_prefill"
    try:
        while offset < STAGES[-1]:
            if time.perf_counter() - prefill_started >= args.max_seconds:
                status, reason = "incomplete", "experiment wall-time budget reached"
                break
            available = available_memory_mib()
            if available < args.min_available_mib:
                status, reason = "incomplete", "available-memory budget reached"
                break
            if storage is not None:
                from storage_reservation import StoragePressureError

                try:
                    storage_state = storage.maintain()
                except StoragePressureError as exc:
                    adapter.emit_event("storage_reservation_exhausted", exc.details)
                    raise
                if storage_state["released_bytes"]:
                    adapter.emit_event("storage_reservation_adjusted", storage_state)
            while (
                next_stage_index < len(stage_targets) and stage_targets[next_stage_index] <= offset
            ):
                next_stage_index += 1
            next_target = STAGES[-1]
            if next_periodic > offset:
                next_target = min(next_target, next_periodic)
            if next_stage_index < len(stage_targets):
                next_target = min(next_target, stage_targets[next_stage_index])
            next_segment_boundary = (
                (offset // GOVERNANCE_SEGMENT_LIMIT) + 1
            ) * GOVERNANCE_SEGMENT_LIMIT
            next_target = min(next_target, next_segment_boundary)
            end = min(offset + args.block_size, next_target)
            chunk = torch.tensor(stream_ids[offset:end], dtype=torch.long, device=device)[None, :]
            position_ids = torch.arange(offset, end, dtype=torch.long, device=device)[None, :]
            logits = adapter.forward(chunk, position_ids=position_ids)
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"nonfinite stream logits at positions {offset}:{end}")
            offset = end
            check_cache(adapter, offset)
            requested_stage = offset in STAGES
            periodic_checkpoint = offset == next_periodic
            if requested_stage or periodic_checkpoint:
                checkpoint_root = output_dir / "attempts" / attempt_id if governor else output_dir
                path = checkpoint_path(checkpoint_root, offset)
                save_checkpoint(
                    adapter,
                    path,
                    stream_sha256=stream_sha256,
                    model_sha256=model_sha256,
                    experiment_id=experiment_id,
                    exclusive=governor is not None,
                )
                entry = checkpoint_entry(
                    offset,
                    prefill_started,
                    previous_checkpoint_time,
                    adapter,
                    device,
                    stream_sha256,
                    path.relative_to(output_dir),
                    experiment_id=experiment_id,
                )
                entry["checkpoint_sha256"] = digest(path)
                if governor is not None and event_sink is not None and rag is not None:
                    from governed_recovery import record_evidence_prefixes

                    verify_checkpoint_history(
                        [*progress_entries, entry], output_dir, experiment_id, stream_sha256
                    )
                    checkpoint_governance = verify_governance_evidence(
                        governor, output_dir / "attempts" / attempt_id
                        / "checkpoint-audits" / f"position-{offset:06d}"
                    )
                    entry["governance_verification"] = checkpoint_governance
                    entry["cross_system_verification"] = verify_all_attempt_evidence(
                        governor, output_dir, experiment_id, attempt_id, require_rag=False
                    )
                    attempt_root = output_dir / "attempts" / attempt_id
                    entry["evidence_prefixes"] = record_evidence_prefixes(output_dir, [
                        governor.journal, output_dir / "rag-events.jsonl",
                        output_dir / "run-clock.json", output_dir / "prefill-clock.json",
                        *([attempt_root / "rag-preflight.sqlite3"] if args.rag_db else []),
                        *([output_dir / ".storage-reservation.json"] if storage else []),
                        attempt_root / "zeta" / "native_event_log.jsonl",
                        attempt_root / "recall" / "native_event_log.jsonl",
                        attempt_root / "stability" / "native_event_log.jsonl",
                        Path(str(checkpoint_governance["snapshot"])),
                    ])
                append_progress(progress_path, entry)
                progress_entries.append(entry)
                previous_checkpoint_time = time.perf_counter()
                print(
                    f"checkpoint {offset:,}/{STAGES[-1]:,}: "
                    f"{entry['tokens_per_second']:.3f} tokens/s",
                    flush=True,
                )
                if offset == 65_537:
                    preflight["contiguous_staged_run_beyond_65537"] = {
                        "status": "passed",
                        "processed_contiguously_from_position_zero": True,
                        "processed_tokens": offset,
                        "last_position": offset - 1,
                        "cache_positions": expected_positions(offset),
                        "checkpoint": str(path.relative_to(output_dir)),
                    }
                    preflight["status"] = "all_gates_passed"
                    safe_write_json(correctness_path, preflight)
                if requested_stage:
                    next_stage_index += 1
                if periodic_checkpoint:
                    next_periodic += args.checkpoint_interval
    except Exception as exc:
        status = "failed"
        reason = f"{type(exc).__name__}: {exc}"
        error = exc
    if governor is not None:
        governor.workload = "evaluation"
    prefill_seconds = time.perf_counter() - prefill_started
    if status == "running":
        status = "completed"
    retention = []
    native = []
    rag_results = []
    if status == "completed":
        if args.resume and retention_path.exists() and native_path.exists():
            retention = [json.loads(line) for line in retention_path.read_text().splitlines()]
            native = [json.loads(line) for line in native_path.read_text().splitlines()]
            query_seconds = 0.0
            native_seconds = 0.0
            if rag is not None:
                from full_stream_rag import summarize

                query_started = time.perf_counter()
                try:
                    rag_results = rag.evaluate(facts, args.seed)
                    safe_write_json(
                        output_dir / "rag-retrieval-results.json",
                        {"method": "deterministic_source_extraction",
                         "summary": summarize(rag_results), "results": rag_results},
                    )
                except Exception as exc:
                    status = "failed"
                    reason = f"RAG evaluation failed: {type(exc).__name__}: {exc}"
                    error = exc
                    adapter.emit_event(
                        "retention_query_failed",
                        {"error_type": type(exc).__name__, "message": str(exc)},
                    )
                query_seconds = time.perf_counter() - query_started
        else:
            query_started = time.perf_counter()
            try:
                if rag is not None:
                    from full_stream_rag import summarize

                    rag_results = rag.evaluate(facts, args.seed)
                    safe_write_json(
                        output_dir / "rag-retrieval-results.json",
                        {"method": "deterministic_source_extraction",
                         "summary": summarize(rag_results), "results": rag_results},
                    )
                retention = run_retention_queries(
                    model, tokenizer, adapter, facts, offset, device,
                    query_seed=args.seed if args.target_tokens >= 200_000 else None,
                )
                for result in retention:
                    adapter.emit_event(
                        "retention_query_completed",
                        {
                            "fact_id": result["identifier"],
                            "fact_position": result["start"],
                            "source_sha256": stream_sha256,
                            "exact_match": result["exact_match"],
                            "short_prompt_control_exact_match": result["short_prompt_control"][
                                "exact_match"
                            ],
                            "distance_from_query_start_tokens": result[
                                "distance_from_query_start_tokens"
                            ],
                            "query_seconds": result["query_seconds"],
                            "model_forward_calls": result["model_forward_calls"],
                        },
                    )
            except Exception as exc:
                status = "failed"
                reason = f"retention evaluation failed: {type(exc).__name__}: {exc}"
                error = exc
                adapter.emit_event(
                    "retention_query_failed",
                    {"error_type": type(exc).__name__, "message": str(exc)},
                )
            query_seconds = time.perf_counter() - query_started
            native_seconds = None
            if status == "completed":
                native_started = time.perf_counter()
                try:
                    native = run_native_baseline(
                        model, tokenizer, stream_ids, facts, device,
                        governed=governor is not None,
                    )
                except Exception as exc:
                    status = "failed"
                    reason = f"native baseline evaluation failed: {type(exc).__name__}: {exc}"
                    error = exc
                    adapter.emit_event(
                        "native_baseline_failed",
                        {"error_type": type(exc).__name__, "message": str(exc)},
                    )
                else:
                    native_seconds = time.perf_counter() - native_started
            write_jsonl(retention_path, retention)
            write_jsonl(native_path, native)
        evaluation = {
            "query_seconds": query_seconds,
            "native_baseline_seconds": native_seconds,
            "native_prefix_tokens": native[0]["native_prefix_tokens"] if native else None,
        }
    else:
        evaluation = {"query_seconds": None, "native_baseline_seconds": None}
    storage_released = None
    if storage is not None and status == "completed":
        try:
            storage.maintain()
            storage_released = storage.release()
            adapter.emit_event("storage_reservation_released", {"released_bytes": storage_released})
        except Exception as exc:
            status = "failed"
            reason = f"storage reservation release failed: {type(exc).__name__}: {exc}"
            error = exc
            adapter.emit_event("storage_reservation_failed", {"error_type": type(exc).__name__})
    governance_verification = None
    if governor is not None:
        try:
            governance_verification = verify_governance_evidence(
                governor, output_dir / "attempts" / attempt_id / "mathmesh-final"
            )
        except Exception as exc:
            governance_verification = {
                "status": "failed", "error_type": type(exc).__name__, "message": str(exc),
            }
            if status != "failed":
                status = "failed"
                reason = f"governance verification failed: {type(exc).__name__}: {exc}"
                error = exc
    cross_system_verification = None
    if governor is not None and event_sink is not None:
        try:
            cross_system_verification = verify_all_attempt_evidence(
                governor, output_dir, experiment_id, attempt_id,
                require_rag=rag is not None and status == "completed",
            )
            coverage_counts = cross_system_verification.get("counts")
            if status == "completed" and (
                not isinstance(coverage_counts, dict)
                or coverage_counts.get("zeta_model_blocks")
                != adapter.model_forward_calls - resume_forward_calls
            ):
                raise ValueError("Zeta stream block count does not match cross-system evidence")
        except Exception as exc:
            cross_system_verification = {
                "status": "failed", "error_type": type(exc).__name__, "message": str(exc),
            }
            if status != "failed":
                status = "failed"
                reason = f"cross-system verification failed: {type(exc).__name__}: {exc}"
                error = exc
    governed_performance = None
    if status == "completed" and governor is not None:
        try:
            governed_performance = summarize_governed_prefill(
                [
                    event
                    for path in (output_dir / "attempts").glob("*/zeta/native_event_log.jsonl")
                    for event in load_progress(path)
                ],
                load_progress(governor.journal), offset, prefill_seconds,
                allow_replays=args.resume,
            )
        except Exception as exc:
            status = "failed"
            reason = f"governed timing verification failed: {type(exc).__name__}: {exc}"
            error = exc
    retrieval_metrics = summarize_retrieval(
        facts,
        retention,
        target_tokens=STAGES[-1],
        native_position_limit=int(model.config.max_position_embeddings),
    )
    final_event = (
        "experiment_completed"
        if status == "completed"
        else "experiment_failed"
        if status == "failed"
        else "experiment_interrupted"
    )
    adapter.emit_event(
        final_event,
        {
            "status": status,
            "processed_tokens": offset,
            "final_position": offset - 1 if offset else None,
            "model_forward_calls": adapter.model_forward_calls,
            "elapsed_seconds": prefill_seconds,
            "stream_sha256": stream_sha256,
            "retrieval_exact_matches": retrieval_metrics["exact_match"]["exact_matches"],
            "retrieval_attempted": retrieval_metrics["exact_match"]["attempted"],
            "reason": reason,
        },
    )
    if cross_system_verification is not None and cross_system_verification["status"] == "verified":
        try:
            cross_system_verification = verify_all_attempt_evidence(
                governor, output_dir, experiment_id, attempt_id,
                require_rag=rag is not None and status == "completed",
            )
        except Exception as exc:
            cross_system_verification = {
                "status": "failed", "error_type": type(exc).__name__, "message": str(exc),
            }
            if status != "failed":
                status = "failed"
                reason = f"final event verification failed: {type(exc).__name__}: {exc}"
                error = exc
                try:
                    adapter.emit_event(
                        "experiment_failed", {"error_type": type(exc).__name__, "message": str(exc)}
                    )
                except Exception as report_error:
                    cross_system_verification["report_error"] = (
                        f"{type(report_error).__name__}: {report_error}"
                    )
    total_elapsed = (
        time.time() - run_started_at if run_started_at is not None and args.resume
        else time.perf_counter() - started
    )
    if run_started_at is not None and total_elapsed < prefill_seconds:
        raise RuntimeError("run clock moved backwards")
    if governed_performance is not None and status == "completed":
        end_to_end = offset / total_elapsed
        governed_performance.update({
            "end_to_end_seconds": total_elapsed,
            "end_to_end_tokens_per_second": end_to_end,
            "end_to_end_baseline_multiple": end_to_end / BASELINE_PREFILL_TOKENS_PER_SECOND,
            "governed_15x_target_met": end_to_end >= 141.95,
            "prefill_15x_target_met": (
                governed_performance["prefill_excluding_scheduler_wait_tokens_per_second"] >= 141.95
            ),
            "model_forward_baseline_multiple": (
                governed_performance["model_forward_tokens_per_second"]
                / BASELINE_PREFILL_TOKENS_PER_SECOND
            ),
            "prefill_excluding_wait_baseline_multiple": (
                governed_performance["prefill_excluding_scheduler_wait_tokens_per_second"]
                / BASELINE_PREFILL_TOKENS_PER_SECOND
            ),
        })
    segment_records = governance_segment_records(STAGES[-1], offset)
    rag_metrics = None
    if rag is not None:
        from full_stream_rag import summarize as summarize_rag

        rag_metrics = summarize_rag(rag_results)
    resource_results = {
        "experiment_id": experiment_id,
        "attempt_id": attempt_id,
        "status": status,
        "evidence_index_required": args.rag_db is not None,
        "governance_verification": governance_verification,
        "recovery_verification": recovery_verification,
        "cross_system_verification": cross_system_verification,
        "reason": reason,
        "processed_tokens": offset,
        "requested_tokens": STAGES[-1],
        "checkpoint_milestones": [stage for stage in STAGES if stage % 50_000 == 0],
        "checkpoint_interval_tokens": args.checkpoint_interval,
        "storage_reservation": {
            "capacity_mib": reserve_storage_mib,
            "headroom_mib": STORAGE_HEADROOM_MIB,
            "staging_mib": STORAGE_STAGING_MIB,
            "released_bytes_at_completion": storage_released,
        } if storage is not None else None,
        "resume_offset_tokens": resume_offset,
        "prior_prefill_seconds": prior_prefill_seconds,
        "timing_scope": (
            "elapsed wall time, including earlier attempts and downtime"
            if args.resume else "elapsed monotonic time for this attempt"
        ),
        "final_position": offset - 1 if offset else None,
        "stream_model_forward_calls": adapter.model_forward_calls,
        "optimization": {
            "mode": "causal_blockwise_prefill",
            "block_size_tokens": args.block_size,
            "cache_window_tokens": WINDOW,
            "sink_tokens": SINKS,
        },
        "governance_segmentation": {
            "request_limit_tokens": GOVERNANCE_SEGMENT_LIMIT,
            "execution_scope": "local model inference; no external model request was sent to MathMesh",
            "segment_count": len(segment_records),
            "segments": segment_records,
        },
        "native_position_limit": int(model.config.max_position_embeddings),
        "experimental_position_limit": MAX_POSITIONS,
        "position_extension_probe": preflight["actual_model_target_position_probe"],
        "native_adapter_limit_check": preflight["native_adapter_limit_check"],
        "seed": args.seed,
        "fact_positions": [int(fact["target_position"]) for fact in facts],
        "source_provenance": provenance,
        "model_load_seconds": model_load_seconds,
        "prefill_seconds": prefill_seconds,
        "tokens_per_second": offset / prefill_seconds if prefill_seconds else None,
        "governed_performance": governed_performance,
        "evaluation": evaluation,
        "total_elapsed_seconds": total_elapsed,
        "total_cpu_seconds": time.process_time() - cpu_started,
        "peak_rss_mib": peak_rss_mib(),
        "peak_gpu_memory_mib": peak_gpu_memory_mib(device),
        "final_cache_bytes": adapter.cache.storage_bytes(),
        "final_cache_positions": expected_positions(offset),
        "environment": environment,
        "device": str(device),
        "precision": str(next(model.parameters()).dtype),
        "stream_sha256": stream_sha256,
        "corpus_sha256": corpus_sha256,
        "experiment_budget": {
            "max_seconds": args.max_seconds,
            "minimum_available_memory_mib": args.min_available_mib,
        },
        "retention_exact_matches": retrieval_metrics["exact_match"]["exact_matches"],
        "retention_fact_count": len(retention),
        "retrieval_metrics": retrieval_metrics,
        "rag_retrieval": rag_metrics,
        "native_completed_queries": sum(item.get("status") == "completed" for item in native),
    }
    safe_write_json(resource_path, resource_results)
    final_status = (
        f"{STAGES[-1]:,} TOKEN PROCESSING PASS"
        if status == "completed" and len(retention) == len(facts)
        else "PARTIAL"
        if offset > 0
        else "BLOCKED"
        if status != "failed"
        else "NO-GO"
    )
    write_final_report(
        output_dir / "FINAL_REPORT.md",
        final_status,
        offset,
        facts,
        retention,
        native,
        {
            **resource_results,
            "native_prefix_tokens": evaluation.get("native_prefix_tokens"),
        },
    )
    if status == "completed" and args.rag_db is not None:
        from governed_recovery import snapshot_rag_database, write_evidence_index

        if rag is None:
            raise RuntimeError("RAG client is missing during evidence finalization")
        try:
            snapshot_rag_database(
                args.rag_db, output_dir / "rag-snapshot.sqlite3", stream_id=experiment_id,
                token_count=offset, token_sha256=rag.token_hash, manifest_sha256=rag.manifest_hash,
            )
            write_system_reports(output_dir, resource_results)
            write_evidence_index(output_dir)
        except Exception as exc:
            reason = f"evidence preservation failed: {type(exc).__name__}: {exc}"
            resource_results.update({
                "status": "failed", "reason": reason,
                "cross_system_verification": {"status": "failed", "message": reason},
            })
            adapter.emit_event(
                "experiment_failed", {"error_type": type(exc).__name__, "message": reason}
            )
            safe_write_json(resource_path, resource_results)
            write_final_report(
                output_dir / "FINAL_REPORT.md", "PARTIAL", offset, facts, retention, native,
                {**resource_results, "native_prefix_tokens": evaluation.get("native_prefix_tokens")},
            )
            raise RuntimeError(reason) from exc
    print(f"experiment status: {final_status}; output: {output_dir}", flush=True)
    if error is not None:
        raise RuntimeError(f"experiment failed: {reason}") from error
    if status == "incomplete":
        raise RuntimeError(f"experiment is resumable but incomplete: {reason}")


def main() -> None:
    with contextlib.ExitStack() as exit_stack:
        _main(exit_stack)


if __name__ == "__main__":
    main()
