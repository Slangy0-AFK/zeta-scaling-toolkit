import json

import pytest

from zeta_scaling_toolkit.native_events import NativeEventLog


def test_native_events_deliver_and_preserve_identifiers(tmp_path):
    received = []
    path = tmp_path / "events.jsonl"
    events = NativeEventLog(
        path,
        experiment_id="experiment",
        action_id="action",
        parent_action_id="parent",
        consumers=(received.append,),
    )
    events("model_forward", {"position": 42})
    recorded = json.loads(path.read_text())
    assert recorded == received[0]
    assert recorded["repository"] == "zeta-scaling-toolkit"
    assert recorded["experiment_id"] == "experiment"
    assert recorded["action_id"] == "action"
    assert recorded["parent_action_id"] == "parent"
    with pytest.raises(FileExistsError):
        NativeEventLog(path, experiment_id="experiment", action_id="action", parent_action_id=None)
