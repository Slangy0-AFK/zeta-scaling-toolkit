"""Prepare independent target positions without exposing answers to retrieval."""

from __future__ import annotations

import random
from typing import TypedDict


class RunPlan(TypedDict):
    seed: int
    target_positions: list[int]


class Fact(TypedDict):
    identifier: str
    value: str
    start: int
    end: int


class Dataset(TypedDict):
    seed: int
    facts: list[Fact]


def plan_runs(seeds: list[int]) -> list[RunPlan]:
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("exactly five distinct seeds are required")
    used: list[int] = []
    runs = []
    for seed in seeds:
        rng = random.Random(seed)
        positions = []
        for low, high in (
            (128, 9_999), (10_000, 89_999), (90_000, 109_999),
            (110_000, 189_999), (190_000, 199_499),
        ):
            for _ in range(1000):
                position = rng.randint(low, high)
                if all(abs(position - previous) >= 500 for previous in used + positions):
                    positions.append(position)
                    break
            else:
                raise ValueError("no sufficiently separated target positions remain")
        used.extend(positions)
        runs.append({"seed": seed, "target_positions": positions})
    return runs


def verify_independence(runs: list[Dataset]) -> None:
    if len(runs) != 5:
        raise ValueError("exactly five completed datasets are required")
    seeds = set()
    identifiers = set()
    values = set()
    positions = set()
    for run in runs:
        seed = run["seed"]
        if seed in seeds:
            raise ValueError("run seeds are not unique")
        seeds.add(seed)
        facts = run["facts"]
        if not isinstance(facts, list) or len(facts) < 5:
            raise ValueError("each run needs at least five facts")
        starts = []
        for fact in facts:
            identifier, value, start, end = (
                fact["identifier"], fact["value"], fact["start"], fact["end"]
            )
            if not identifier or not value or not 0 <= start < end <= 200_000:
                raise ValueError("fact identifiers, values and token spans must be valid")
            span = set(range(start, end))
            if identifier in identifiers or value in values or span & positions:
                raise ValueError("facts, values, and actual positions must not be reused")
            identifiers.add(identifier)
            values.add(value)
            positions.update(span)
            starts.append(start)
        if not (any(0 <= start < 10_000 for start in starts)
                and any(90_000 <= start < 110_000 for start in starts)
                and any(190_000 <= start < 200_000 for start in starts)
                and any(10_000 <= start < 90_000 for start in starts)
                and any(110_000 <= start < 190_000 for start in starts)):
            raise ValueError("fact coverage is missing a required position range")
