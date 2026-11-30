# Copyright (c) 2026, LCK-Andy.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Run manifest and append-only JSONL events (standard library only).

The manifest records the environment once per population workspace. Events are
written to a per-member ``events.jsonl`` so a training process never needs a
lock and a killed process cannot interleave another member's records.
"""

import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
import warnings
from pathlib import Path

from .pbt_utils import atomic_json

SCHEMA_VERSION = 1
PACKAGES = ("async-pbt", "torch", "rl-games", "numpy", "PyYAML")


def _package_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_commit(start):
    """Best-effort commit id; CI provides GITHUB_SHA and local runs may have git."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        import subprocess

        completed = subprocess.run(
            ["git", "-C", str(start), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if completed.returncode == 0:
            return completed.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def build_manifest(pbt_config, *, argv=None, extra=None):
    """Build a JSON-safe environment snapshot; member identity is intentionally omitted."""
    config = dict(pbt_config or {})
    config.pop("policy_idx", None)
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": time.time(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "argv": list(argv or []),
        "git_commit": _git_commit(os.getcwd()),
        "packages": _package_versions(),
        "pbt": config,
        **(extra or {}),
    }


def write_manifest(workspace, pbt_config, *, argv=None, extra=None):
    """Write ``manifest.json`` once. Later members keep the first environment snapshot."""
    path = Path(workspace) / "manifest.json"
    if path.exists():
        return path
    try:
        atomic_json(path, build_manifest(pbt_config, argv=argv, extra=extra))
    except (OSError, TypeError, ValueError) as error:
        warnings.warn(f"Could not write run manifest {path}: {error}", RuntimeWarning, stacklevel=2)
    return path


class EventLog:
    """Append-only JSONL audit log. One writer (member) per file."""

    def __init__(self, path, *, member=None):
        self.path = Path(path)
        self.member = member
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._warned = False

    def emit(self, event, **fields):
        record = {
            "schema_version": SCHEMA_VERSION,
            "time": time.time(),
            "member": self.member,
            "event": event,
            **fields,
        }
        try:
            line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
        except (TypeError, ValueError) as error:
            self._warn(f"Could not serialize event {event}: {error}")
            return record
        try:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as error:
            self._warn(f"Could not append to event log {self.path}: {error}")
        return record

    def _warn(self, message):
        if not self._warned:
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            self._warned = True
