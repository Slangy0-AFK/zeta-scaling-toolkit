"""Verify durable, fail-closed storage reservation handling."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/context-100k-experiment-v2"))
import storage_reservation  # noqa: E402


def reservation(path, *, resume=False, run_id="run"):
    return storage_reservation.StorageReservation(
        path, run_id=run_id, resume=resume, capacity=8192, headroom=4096, staging=4096
    )


def test_storage_reservation_persists_across_restart_and_refuses_other_runs(tmp_path):
    path = tmp_path / ".storage-reservation"
    with reservation(path) as first:
        assert path.stat().st_blocks * 512 >= 8192
        assert first.maintain()["reserved_bytes"] == 8192
    with pytest.raises(FileExistsError):
        with reservation(path):
            pass
    with pytest.raises(ValueError, match="does not match"):
        with reservation(path, resume=True, run_id="other"):
            pass
    assert path.exists()
    with reservation(path, resume=True) as restored:
        assert restored.release() == 8192
    assert not path.exists()
    assert (tmp_path / ".storage-reservation.json").is_file()


def test_storage_reservation_releases_blocks_under_pressure(tmp_path, monkeypatch):
    path = tmp_path / ".storage-reservation"
    with reservation(path) as reserved:
        values = iter((1024, 8192))
        monkeypatch.setattr(
            storage_reservation.shutil, "disk_usage",
            lambda _path: SimpleNamespace(free=next(values)),
        )
        result = reserved.maintain()
        assert result == {"free_bytes": 8192, "reserved_bytes": 0, "released_bytes": 8192}
        assert reserved.release() == 0


def test_storage_reservation_stops_when_headroom_cannot_be_restored(tmp_path, monkeypatch):
    path = tmp_path / ".storage-reservation"
    with reservation(path) as reserved:
        monkeypatch.setattr(
            storage_reservation.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0)
        )
        with pytest.raises(OSError, match="headroom exhausted"):
            reserved.maintain()
    assert path.exists()
