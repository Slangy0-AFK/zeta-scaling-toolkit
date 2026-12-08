"""Contract tests for the AI Reliability & Operations Framework adapter."""

import importlib
import time

import pytest
import torch

from zeta_scaling_toolkit import (
    ZetaAdapter,
    ZetaAdapterError,
    handle_framework_request,
    handle_request,
)


def request(operation="non_collapsing_attention"):
    query = torch.randn(1, 2, 4)
    key = torch.randn(1, 3, 4)
    value = torch.randn(1, 3, 4)
    return {
        "trace_id": "trace-123",
        "module": "zeta",
        "input": {
            "operation": operation,
            "query": query,
            "key": key,
            "value": value,
        },
        "context": {},
    }


def test_framework_import_path_and_non_collapsing_attention_response():
    imported = importlib.import_module("zeta_scaling_toolkit.adapter")
    response = imported.handle_request(request())

    assert response["trace_id"] == "trace-123"
    assert response["module"] == "zeta"
    assert response["status"] == "success"
    assert response["error"] is None
    assert response["result"]["operation"] == "non_collapsing_attention"
    assert response["result"]["output"].shape == (1, 2, 4)
    assert handle_request(request())["status"] == "success"


def test_imported_function_entry_point_maps_actual_coordinator_payload():
    module_request = request()["input"]
    context = {"recall": {"items": ["fact-1"]}}
    coordinator_payload = {
        "trace_id": "trace-coordinator",
        "request": module_request,
        "context": context,
    }

    response = handle_framework_request(coordinator_payload)

    assert response["trace_id"] == "trace-coordinator"
    assert response["module"] == "zeta"
    assert response["status"] == "success"
    assert response["result"]["output"].shape == (1, 2, 4)
    assert coordinator_payload["context"] is context
    assert context == {"recall": {"items": ["fact-1"]}}


def test_grouped_query_attention_runs_with_framework_envelope():
    payload = request("grouped_query_attention")
    payload["input"]["query"] = torch.randn(1, 2, 3, 4)
    payload["input"]["key"] = torch.randn(1, 1, 3, 4)
    payload["input"]["value"] = torch.randn(1, 1, 3, 4)

    response = ZetaAdapter().execute(payload)

    assert response["trace_id"] == payload["trace_id"]
    assert response["result"]["output"].shape == (1, 3, 8)


def test_invalid_envelope_and_operation_return_inspectable_error():
    with pytest.raises(ZetaAdapterError) as missing_trace:
        ZetaAdapter().execute({"module": "zeta"})
    assert missing_trace.value.code == "invalid_request"
    assert missing_trace.value.as_response() == {
        "trace_id": None,
        "module": "zeta",
        "status": "error",
        "result": None,
        "error": {
            "code": "invalid_request",
            "message": "request is missing required fields: context, input, trace_id",
        },
    }

    payload = request()
    payload["input"]["operation"] = "unknown"
    with pytest.raises(ZetaAdapterError) as invalid_operation:
        ZetaAdapter().execute(payload)
    assert invalid_operation.value.trace_id == "trace-123"
    assert invalid_operation.value.code == "invalid_input"
    assert invalid_operation.value.as_response()["status"] == "error"


def test_module_and_context_types_are_validated():
    payload = request()
    payload["module"] = None
    with pytest.raises(ZetaAdapterError) as invalid_module:
        ZetaAdapter().execute(payload)
    assert invalid_module.value.code == "invalid_request"

    payload = request()
    payload["context"] = None
    with pytest.raises(ZetaAdapterError) as invalid_context:
        ZetaAdapter().execute(payload)
    assert invalid_context.value.trace_id == "trace-123"
    assert invalid_context.value.code == "invalid_request"

    payload["context"] = {"timeout_seconds": 10**1000}
    with pytest.raises(ZetaAdapterError) as unrepresentable_timeout:
        ZetaAdapter().execute(payload)
    assert unrepresentable_timeout.value.code == "invalid_request"


def test_imported_function_entry_point_rejects_malformed_coordinator_payload():
    with pytest.raises(ZetaAdapterError) as invalid_request:
        handle_framework_request({"trace_id": "trace-bad", "context": {}})

    assert invalid_request.value.trace_id == "trace-bad"
    assert invalid_request.value.code == "invalid_request"
    assert invalid_request.value.as_response()["status"] == "error"


def test_context_timeout_is_bounded_and_expired_operation_fails(monkeypatch):
    payload = request()
    payload["context"]["timeout_seconds"] = 0.001

    def slow_operation(_cls, _input_data):
        time.sleep(0.01)
        return "non_collapsing_attention", torch.empty(0)

    monkeypatch.setattr(ZetaAdapter, "_execute_operation", slow_operation)
    with pytest.raises(ZetaAdapterError) as timeout:
        ZetaAdapter(timeout_seconds=0.005).execute(payload)

    assert timeout.value.trace_id == "trace-123"
    assert timeout.value.code == "timeout"
    assert timeout.value.as_response()["result"] is None


def test_invalid_timeout_configuration_is_not_a_success(monkeypatch):
    monkeypatch.setenv("ZETA_ADAPTER_TIMEOUT_SECONDS", "not-a-number")
    with pytest.raises(ZetaAdapterError) as configuration_error:
        handle_request(request())

    assert configuration_error.value.trace_id == "trace-123"
    assert configuration_error.value.code == "configuration_error"


def test_execution_failure_is_reported_with_the_original_trace_id(monkeypatch):
    payload = request()

    def failed_operation(_cls, _input_data):
        raise RuntimeError("attention execution failed")

    monkeypatch.setattr(ZetaAdapter, "_execute_operation", failed_operation)
    with pytest.raises(ZetaAdapterError) as execution_error:
        ZetaAdapter().execute(payload)

    assert execution_error.value.trace_id == "trace-123"
    assert execution_error.value.code == "execution_error"
    assert execution_error.value.as_response()["error"]["message"] == ("attention execution failed")


def test_request_and_prior_context_are_not_mutated():
    payload = request()
    prior_context = {"recall": {"sources": ["source-1"]}}
    payload["context"] = prior_context
    query = payload["input"]["query"]
    query_before = query.clone()

    response = ZetaAdapter().execute(payload)

    assert response["trace_id"] == payload["trace_id"]
    assert payload["context"] is prior_context
    assert prior_context == {"recall": {"sources": ["source-1"]}}
    assert torch.equal(query, query_before)


def test_malformed_attention_input_is_not_returned_as_success():
    payload = request()
    payload["input"]["value"] = "not a tensor"

    with pytest.raises(ZetaAdapterError) as invalid_input:
        handle_request(payload)

    assert invalid_input.value.code == "invalid_input"
    assert invalid_input.value.as_response()["status"] == "error"
