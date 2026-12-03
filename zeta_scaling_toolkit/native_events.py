"""Native, opt-in execution events for coordinated experiments."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path


class NativeEventLog:
    """Write Zeta events before delivering them to explicitly configured consumers."""

    def __init__(
        self,
        path: Path,
        *,
        experiment_id: str,
        action_id: str,
        parent_action_id: str | None,
        consumers: tuple[Callable[[Mapping[str, object]], None], ...] = (),
    ) -> None:
        for value in (experiment_id, action_id, parent_action_id):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("event identifiers must be nonempty strings")
        if not experiment_id or not action_id:
            raise ValueError("experiment_id and action_id are required")
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8"):
            pass
        self.experiment_id = experiment_id
        self.action_id = action_id
        self.parent_action_id = parent_action_id
        self.consumers = consumers

    def __call__(self, kind: str, details: dict[str, object]) -> None:
        if not kind or not isinstance(details, dict):
            raise ValueError("event kind and details are required")
        event: dict[str, object] = {
            "schema_version": 1,
            "event_id": uuid.uuid4().hex,
            "experiment_id": self.experiment_id,
            "action_id": self.action_id,
            "parent_action_id": self.parent_action_id,
            "repository": "zeta-scaling-toolkit",
            "component": "model_adapter",
            "operation": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "failed" if kind.endswith("_failed") else "completed",
            "evidence_location": str(self.path),
            "details": details,
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        for consumer in self.consumers:
            consumer(event)
