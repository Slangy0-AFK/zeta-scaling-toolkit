"""Run a pinned SmolLM2 position-extension experiment."""

import argparse
import hashlib
import importlib
import json
import os
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
import uuid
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
GOVERNANCE_SEGMENT_LIMIT = 6_000
ATOL, RTOL = 2e-4, 1e-4
ROPE_ATOL = 5e-3
BASELINE_PREFIX_LENGTH = 8064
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
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def build_native_event_sink(
    output_dir: Path,
    experiment_id: str,
    action_id: str,
    facts: list[dict[str, object]],
    stream_sha256: str,
    recall_source: Path,
    stability_source: Path,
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
    process_monitor = process_monitor_type(
        attempt / "stability" / "native_event_log.jsonl", experiment_id, action_id
    )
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
        if kind == "checkpoint_saved":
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


def generate_facts(tokenizer) -> list[dict[str, object]]:
    rng = random.Random(SEED)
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


def build_stream(tokenizer, corpus_path: Path) -> tuple[list[int], list[dict[str, object]], str]:
    if not corpus_path.is_file():
        raise FileNotFoundError(f"the local corpus is required: {corpus_path}")
    corpus_bytes = corpus_path.read_bytes()
    corpus = corpus_bytes.decode("utf-8")
    facts = generate_facts(tokenizer)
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
        os.replace(temp_path, path)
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
) -> int:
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
    return results["status"] == "completed"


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
    for _ in range(12):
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
) -> list[dict[str, object]]:
    results = []
    for fact in facts:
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
) -> list[dict[str, object]]:
    prefix_length = min(BASELINE_PREFIX_LENGTH, len(stream_ids))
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
    position_rows = [
        f"| {band} | {counts['exact_matches']}/{counts['attempted']} | "
        f"{counts['accuracy'] if counts['accuracy'] is not None else 'not run'} |"
        for band, counts in position_metrics.items()
    ]
    lines = [
        "# Final report",
        "",
        f"**Status: {status}.**",
        "",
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
        f"The native model's configured context length is 8,192 tokens. The matched native prefix run used "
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--target-tokens", type=int, default=100_000)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--fact-positions", type=int, nargs="+", default=None)
    parser.add_argument("--max-seconds", type=float, default=43_200)
    parser.add_argument("--min-available-mib", type=float, default=1024)
    parser.add_argument("--experiment-id")
    parser.add_argument("--recall-source", type=Path)
    parser.add_argument("--stability-source", type=Path)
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
    attempt_id = uuid.uuid4().hex
    configure_experiment(args.target_tokens, args.fact_positions)
    if (
        args.max_seconds <= 0
        or args.min_available_mib < 1024
        or not 1 <= args.block_size <= DEFAULT_BLOCK_SIZE
    ):
        raise ValueError("invalid runtime or memory budget")
    provenance = source_provenance()
    snapshot = args.snapshot.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    resource_path = output_dir / "resource-results.json"
    retention_path = output_dir / "retention-results.jsonl"
    native_path = output_dir / "native-baseline.jsonl"
    correctness_path = output_dir / "CORRECTNESS_RESULTS.json"
    stream_path = output_dir / "stream.safetensors"
    generated_paths = (progress_path, resource_path, retention_path, native_path, stream_path)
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

    started = time.perf_counter()
    cpu_started = time.process_time()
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
    if model.config.model_type != "llama" or int(model.config.max_position_embeddings) != 8192:
        raise RuntimeError("the loaded checkpoint does not match the recorded native Llama context")
    model_sha256 = digest(snapshot / "model.safetensors")
    tokenizer_sha256 = digest(snapshot / "tokenizer.json")
    stream_ids, facts, corpus_sha256 = build_stream(tokenizer, args.corpus)
    stream_sha256 = token_digest(stream_ids)
    if len(stream_ids) != STAGES[-1]:
        raise AssertionError(f"constructed stream does not contain exactly {STAGES[-1]:,} tokens")

    progress_entries = load_progress(progress_path)
    prior_prefill_seconds = 0.0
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

    event_sink: Callable[[str, dict[str, object]], None] | None = None
    if args.recall_source and args.stability_source:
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
            "governance_request_limit_tokens": GOVERNANCE_SEGMENT_LIMIT,
        },
    )
    offset = 0
    previous_checkpoint_time = time.perf_counter()
    if args.resume and progress_entries:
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
        restored = restore_checkpoint(
            adapter,
            path,
            stream_sha256=stream_sha256,
            model_sha256=model_sha256,
            model_forward_calls=model_forward_calls,
            device=device,
            experiment_id=experiment_id,
        )
        if restored != offset:
            raise ValueError("checkpoint position differs from progress.jsonl")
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
    prefill_started = time.perf_counter() - prior_prefill_seconds
    status = "running"
    reason = None
    stage_targets = [stage for stage in STAGES if stage > offset]
    next_stage_index = 0
    next_periodic = ((offset // CHECKPOINT_INTERVAL) + 1) * CHECKPOINT_INTERVAL
    error = None
    try:
        while offset < STAGES[-1]:
            if time.perf_counter() - prefill_started >= args.max_seconds:
                status, reason = "incomplete", "experiment wall-time budget reached"
                break
            available = available_memory_mib()
            if available < args.min_available_mib:
                status, reason = "incomplete", "available-memory budget reached"
                break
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
                path = checkpoint_path(output_dir, offset)
                save_checkpoint(
                    adapter,
                    path,
                    stream_sha256=stream_sha256,
                    model_sha256=model_sha256,
                    experiment_id=experiment_id,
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
                    next_periodic += CHECKPOINT_INTERVAL
    except Exception as exc:
        status = "failed"
        reason = f"{type(exc).__name__}: {exc}"
        error = exc
    prefill_seconds = time.perf_counter() - prefill_started
    if status == "running":
        status = "completed"
    retention = []
    native = []
    if status == "completed":
        if args.resume and retention_path.exists() and native_path.exists():
            retention = [json.loads(line) for line in retention_path.read_text().splitlines()]
            native = [json.loads(line) for line in native_path.read_text().splitlines()]
            query_seconds = 0.0
            native_seconds = 0.0
        else:
            query_started = time.perf_counter()
            try:
                retention = run_retention_queries(model, tokenizer, adapter, facts, offset, device)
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
                    native = run_native_baseline(model, tokenizer, stream_ids, facts, device)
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
            "native_prefix_tokens": min(BASELINE_PREFIX_LENGTH, offset),
        }
    else:
        evaluation = {"query_seconds": None, "native_baseline_seconds": None}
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
    total_elapsed = time.perf_counter() - started
    segment_records = governance_segment_records(STAGES[-1], offset)
    resource_results = {
        "experiment_id": experiment_id,
        "attempt_id": attempt_id,
        "status": status,
        "reason": reason,
        "processed_tokens": offset,
        "requested_tokens": STAGES[-1],
        "checkpoint_milestones": [stage for stage in STAGES if stage % 50_000 == 0],
        "resume_offset_tokens": offset if args.resume else 0,
        "prior_prefill_seconds": prior_prefill_seconds,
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
        "seed": SEED,
        "fact_positions": [int(fact["target_position"]) for fact in facts],
        "source_provenance": provenance,
        "model_load_seconds": model_load_seconds,
        "prefill_seconds": prefill_seconds,
        "tokens_per_second": offset / prefill_seconds if prefill_seconds else None,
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
    print(f"experiment status: {final_status}; output: {output_dir}", flush=True)
    if error is not None:
        raise RuntimeError(f"experiment failed: {reason}") from error
    if status == "incomplete":
        raise RuntimeError(f"experiment is resumable but incomplete: {reason}")


if __name__ == "__main__":
    main()
