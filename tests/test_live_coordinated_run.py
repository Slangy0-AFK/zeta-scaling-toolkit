import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/context-100k-experiment-v2"))
import live_coordinated_run as live  # noqa: E402


@pytest.mark.parametrize(
    "verdict",
    [
        {"admitted": False, "authenticated": True},
        {"admitted": True, "authenticated": False},
    ],
)
def test_denied_or_unauthenticated_action_never_reaches_token_reservation(monkeypatch, verdict):
    def forbidden(*args, **kwargs):
        raise AssertionError("denied action reached budget bridge")

    monkeypatch.setattr(live, "budget", forbidden)
    with pytest.raises(PermissionError):
        live.reserve(Path("/unused"), verdict, "agent", "session", "prompt", 1024)
