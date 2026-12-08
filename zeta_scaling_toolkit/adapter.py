"""In-process request adapter for the AI Reliability & Operations Framework."""

from __future__ import annotations

import logging
import math
import numbers
import os
from collections.abc import Mapping
from time import monotonic
from typing import Any, NoReturn

import torch

from .core import NonCollapsingAttention
from .gqa import GroupedQueryAttention

logger = logging.getLogger(__name__)
_DEFAULT_TIMEOUT_SECONDS = 30.0
_ENVELOPE_KEYS = {"trace_id", "module", "input", "context"}


class ZetaAdapterError(RuntimeError):
    """A failed framework request with a stable, inspectable error response."""

    def __init__(
        self,
        trace_id: str | None,
        code: str,
        message: str,
    ) -> None:
        super().__init__(message)
        self.trace_id = trace_id
        self.code = code

    def as_response(self) -> dict[str, Any]:
        """Return the standard error shape without treating it as a success."""
        return {
            "trace_id": self.trace_id,
            "module": "zeta",
            "status": "error",
            "result": None,
            "error": {"code": self.code, "message": str(self)},
        }


class ZetaAdapter:
    """Execute supported Zeta operations through the coordinator's mapping contract.

    ``timeout_seconds`` is an execution budget. Since PyTorch operations run
    synchronously in-process, an over-budget operation is rejected after it
    returns; an already-running kernel cannot be interrupted safely.
    """

    def __init__(self, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, numbers.Real):
            raise ValueError("timeout_seconds must be a positive finite number")
        try:
            timeout_budget = float(timeout_seconds)
        except OverflowError:
            raise ValueError("timeout_seconds must be a positive finite number") from None
        if not math.isfinite(timeout_budget) or timeout_budget <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")
        self.timeout_seconds: float = timeout_budget

    @classmethod
    def from_environment(cls) -> ZetaAdapter:
        """Create an adapter using the optional deployment timeout setting."""
        value = os.environ.get("ZETA_ADAPTER_TIMEOUT_SECONDS")
        if value is None:
            return cls()
        try:
            timeout_seconds = float(value)
        except ValueError as exc:
            raise ValueError("ZETA_ADAPTER_TIMEOUT_SECONDS must be a positive number") from exc
        return cls(timeout_seconds)

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Handle the shared trace_id/module/input/context request envelope."""
        trace_id = self._validate_envelope(payload)
        input_data = payload["input"]
        context = payload["context"]
        timeout_seconds = self._timeout_for_context(context, trace_id)
        started = monotonic()

        try:
            operation, output = self._execute_operation(input_data)
        except (TypeError, ValueError) as exc:
            self._raise_error(trace_id, "invalid_input", str(exc))
        except RuntimeError as exc:
            self._raise_error(trace_id, "execution_error", str(exc))

        elapsed = monotonic() - started
        if elapsed > timeout_seconds:
            self._raise_error(
                trace_id,
                "timeout",
                f"operation exceeded its {timeout_seconds:g}-second execution budget",
            )

        logger.info(
            "Zeta adapter request completed",
            extra={"trace_id": trace_id, "zeta_module": "zeta", "operation": operation},
        )
        return {
            "trace_id": trace_id,
            "module": "zeta",
            "status": "success",
            "result": {"operation": operation, "output": output},
            "error": None,
        }

    @staticmethod
    def _extract_trace_id(payload: object) -> str | None:
        if isinstance(payload, Mapping):
            trace_id = payload.get("trace_id")
            return trace_id if isinstance(trace_id, str) else None
        return None

    @classmethod
    def _validate_envelope(cls, payload: object) -> str:
        if not isinstance(payload, Mapping):
            cls._raise_error(None, "invalid_request", "request must be a mapping")
        missing = _ENVELOPE_KEYS.difference(payload)
        if missing:
            cls._raise_error(
                cls._extract_trace_id(payload),
                "invalid_request",
                f"request is missing required fields: {', '.join(sorted(missing))}",
            )
        trace_id = payload["trace_id"]
        if not isinstance(trace_id, str) or not trace_id.strip():
            cls._raise_error(None, "invalid_request", "trace_id must be a non-empty string")
        if not isinstance(payload["module"], str) or payload["module"] != "zeta":
            cls._raise_error(trace_id, "invalid_request", "module must be 'zeta'")
        if not isinstance(payload["input"], Mapping):
            cls._raise_error(trace_id, "invalid_request", "input must be a mapping")
        if not isinstance(payload["context"], Mapping):
            cls._raise_error(trace_id, "invalid_request", "context must be a mapping")
        return trace_id

    def _timeout_for_context(
        self,
        context: Mapping[str, Any],
        trace_id: str,
    ) -> float:
        requested = context.get("timeout_seconds", self.timeout_seconds)
        if isinstance(requested, bool) or not isinstance(requested, (int, float)):
            self._raise_error(
                trace_id,
                "invalid_request",
                "context.timeout_seconds must be a positive finite number",
            )
        try:
            timeout_budget = float(requested)
        except OverflowError:
            self._raise_error(
                trace_id,
                "invalid_request",
                "context.timeout_seconds must be a positive finite number",
            )
        if not math.isfinite(timeout_budget) or timeout_budget <= 0:
            self._raise_error(
                trace_id,
                "invalid_request",
                "context.timeout_seconds must be a positive finite number",
            )
        return min(timeout_budget, self.timeout_seconds)

    @classmethod
    def _execute_operation(cls, input_data: Mapping[str, Any]) -> tuple[str, torch.Tensor]:
        operation = input_data.get("operation")
        if not isinstance(operation, str):
            raise TypeError("operation must be a string")
        if operation == "non_collapsing_attention":
            allowed = {
                "operation",
                "query",
                "key",
                "value",
                "attn_mask",
                "parameters",
            }
            cls._validate_input_keys(input_data, allowed)
            query, key, value = cls._required_tensors(input_data)
            if query.ndim < 1:
                raise ValueError("query must have at least one dimension")
            parameters = input_data.get("parameters", {})
            if not isinstance(parameters, Mapping):
                raise TypeError("parameters must be a mapping")
            attention_options = dict(parameters)
            supported_options = {
                "tau0",
                "tau_min",
                "tau_max",
                "check_finite",
                "length_scaling",
                "train_length",
                "tau_eff_max",
            }
            unsupported = set(attention_options).difference(supported_options)
            if unsupported:
                raise ValueError(
                    "unsupported attention parameters: "
                    + ", ".join(sorted(str(name) for name in unsupported))
                )
            attention = NonCollapsingAttention(
                d_k=query.shape[-1],
                **attention_options,
            ).to(device=query.device)
            output = attention(query, key, value, input_data.get("attn_mask"))
            return operation, output

        if operation == "grouped_query_attention":
            allowed = {"operation", "query", "key", "value", "is_causal"}
            cls._validate_input_keys(input_data, allowed)
            query, key, value = cls._required_tensors(input_data)
            if query.ndim != 4 or key.ndim != 4:
                raise ValueError("query and key must use rank-4 [batch, heads, seq, dim] tensors")
            grouped_attention = GroupedQueryAttention(
                num_query_heads=query.shape[1],
                num_key_value_heads=key.shape[1],
                head_dim=query.shape[-1],
            )
            output = grouped_attention(
                query,
                key,
                value,
                is_causal=input_data.get("is_causal", True),
            )
            return operation, output

        raise ValueError(
            "operation must be 'non_collapsing_attention' or 'grouped_query_attention'"
        )

    @staticmethod
    def _validate_input_keys(input_data: Mapping[str, Any], allowed: set[str]) -> None:
        unsupported = set(input_data).difference(allowed)
        if unsupported:
            names = ", ".join(sorted(str(name) for name in unsupported))
            raise ValueError(f"unsupported input fields: {names}")

    @staticmethod
    def _required_tensors(
        input_data: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tensors = []
        for name in ("query", "key", "value"):
            tensor = input_data.get(name)
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            tensors.append(tensor)
        return tensors[0], tensors[1], tensors[2]

    @staticmethod
    def _raise_error(trace_id: str | None, code: str, message: str) -> NoReturn:
        logger.warning(
            "Zeta adapter request failed",
            extra={"trace_id": trace_id, "zeta_module": "zeta", "error_code": code},
        )
        raise ZetaAdapterError(trace_id, code, message)


def handle_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Handle the shared trace_id/module/input/context request envelope."""
    trace_id = ZetaAdapter._extract_trace_id(request)
    try:
        adapter = ZetaAdapter.from_environment()
    except ValueError as exc:
        ZetaAdapter._raise_error(trace_id, "configuration_error", str(exc))
    return adapter.execute(request)


def handle_framework_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt the coordinator's trace_id/request/context callable payload."""
    trace_id = ZetaAdapter._extract_trace_id(request)
    if not isinstance(request, Mapping):
        ZetaAdapter._raise_error(None, "invalid_request", "request must be a mapping")
    missing = {"trace_id", "request", "context"}.difference(request)
    if missing:
        ZetaAdapter._raise_error(
            trace_id,
            "invalid_request",
            f"coordinator request is missing required fields: {', '.join(sorted(missing))}",
        )
    module_input = request["request"]
    if not isinstance(module_input, Mapping):
        ZetaAdapter._raise_error(
            trace_id,
            "invalid_request",
            "coordinator request.request must be a mapping",
        )
    return handle_request(
        {
            "trace_id": trace_id,
            "module": "zeta",
            "input": module_input,
            "context": request["context"],
        }
    )
