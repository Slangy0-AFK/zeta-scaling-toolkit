"""Reserve disk blocks for a governed experiment without deleting other files."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path


class StoragePressureError(OSError):
    def __init__(self, *, free: int, reserved: int, released: int) -> None:
        super().__init__("storage safety headroom exhausted; stop before the next block")
        self.details = {"free_bytes": free, "reserved_bytes": reserved, "released_bytes": released}


class StorageReservation:
    def __init__(
        self, path: Path, *, run_id: str, resume: bool, capacity: int, headroom: int, staging: int
    ) -> None:
        if not run_id or capacity <= 0 or headroom <= 0 or staging < 0:
            raise ValueError("invalid storage reservation budget")
        self.path = path
        self.metadata = path.with_name(path.name + ".json")
        self.run_id = run_id
        self.resume = resume
        self.capacity = capacity
        self.headroom = headroom
        self.staging = staging
        self.fd: int | None = None

    def __enter__(self) -> StorageReservation:
        flags = os.O_RDWR | os.O_NOFOLLOW
        created = False
        metadata_created = False
        try:
            if self.resume:
                self.fd = os.open(self.path, flags)
            else:
                self.fd = os.open(self.path, flags | os.O_CREAT | os.O_EXCL, 0o600)
                created = True
            info = os.fstat(self.fd)
            if (
                not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_size > self.capacity
            ):
                raise ValueError("storage reservation file is unsafe or has an invalid size")
            if created:
                free = shutil.disk_usage(self.path.parent).free
                if free < self.capacity + self.headroom + self.staging:
                    raise OSError("insufficient free disk for the reservation and safety headroom")
                os.posix_fallocate(self.fd, 0, self.capacity)
                os.fsync(self.fd)
                metadata_fd = os.open(
                    self.metadata, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                )
                with os.fdopen(metadata_fd, "w", encoding="utf-8") as stream:
                    metadata_created = True
                    json.dump(
                        {"run_id": self.run_id, "device": info.st_dev, "inode": info.st_ino,
                         "capacity": self.capacity, "headroom": self.headroom, "staging": self.staging},
                        stream,
                    )
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            else:
                metadata_fd = os.open(self.metadata, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(metadata_fd, "r", encoding="utf-8") as stream:
                    metadata_info = os.fstat(stream.fileno())
                    if (
                        not stat.S_ISREG(metadata_info.st_mode) or metadata_info.st_uid != os.getuid()
                        or metadata_info.st_nlink != 1
                    ):
                        raise ValueError("storage reservation metadata is unsafe")
                    metadata = json.load(stream)
                if metadata != {
                    "run_id": self.run_id, "device": info.st_dev, "inode": info.st_ino,
                    "capacity": self.capacity, "headroom": self.headroom, "staging": self.staging,
                }:
                    raise ValueError("storage reservation does not match the governed run")
            info = os.fstat(self.fd)
            if info.st_blocks * 512 < info.st_size:
                raise OSError("storage reservation is not backed by allocated disk blocks")
            return self
        except BaseException:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            if created:
                self.path.unlink(missing_ok=True)
            if metadata_created:
                self.metadata.unlink(missing_ok=True)
            raise

    def maintain(self) -> dict[str, int]:
        if self.fd is None:
            raise RuntimeError("storage reservation is not open")
        free = shutil.disk_usage(self.path.parent).free
        reserved = os.fstat(self.fd).st_size
        released = min(reserved, max(0, self.headroom + self.staging - free))
        if released:
            remaining = reserved - released
            remaining -= remaining % 4096
            os.ftruncate(self.fd, remaining)
            os.fsync(self.fd)
            released = reserved - remaining
            free = shutil.disk_usage(self.path.parent).free
            reserved = remaining
        if free < self.headroom + self.staging:
            raise StoragePressureError(free=free, reserved=reserved, released=released)
        return {"free_bytes": free, "reserved_bytes": reserved, "released_bytes": released}

    def release(self) -> int:
        if self.fd is None:
            raise RuntimeError("storage reservation is not open")
        info = os.fstat(self.fd)
        path_info = self.path.stat(follow_symlinks=False)
        if (info.st_dev, info.st_ino) != (path_info.st_dev, path_info.st_ino):
            raise RuntimeError("storage reservation file changed unexpectedly")
        self.path.unlink()
        os.close(self.fd)
        self.fd = None
        directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return info.st_size

    def __exit__(self, *_args: object) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
