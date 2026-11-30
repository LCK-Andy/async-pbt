# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Modifications Copyright (c) 2026, LCK-Andy.
# SPDX-License-Identifier: BSD-3-Clause
"""RL-Games full-state checkpoint publication boundary."""

import os
import tempfile
import time
from pathlib import Path

from ...pbt_utils import atomic_yaml, fsync_dir, set_shared_mode, sha256_file
from .runtime import effective_params


def save_pbt_checkpoint(workspace_dir, curr_policy_score, curr_iter, algo, params, **metadata):
    """Publish weights first, then an atomic metadata commit marker."""
    import torch

    root = Path(workspace_dir)
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / ("final.pth" if metadata.get("terminal") else f"{curr_iter:012d}.pth")
    companion = checkpoint.with_suffix(".yaml")

    # Unique temporary name, fsynced file, atomic rename, fsynced directory.
    # The digest travels with the metadata so a later load can detect a
    # truncated or replaced checkpoint before calling torch.load.
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", suffix=".pth.tmp", dir=root)
    os.close(fd)
    try:
        torch.save(algo.get_full_state_weights(), temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        set_shared_mode(temporary)
        os.replace(temporary, checkpoint)
        fsync_dir(root)
        digest = sha256_file(checkpoint)
        size = checkpoint.stat().st_size
    finally:
        Path(temporary).unlink(missing_ok=True)

    record = {
        "schema_version": 2,
        "iteration": int(curr_iter),
        "true_objective": float(curr_policy_score),
        "frame": int(algo.frame),
        "epoch": int(algo.epoch_num),
        "params": effective_params(algo, params),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": digest,
        "checkpoint_size_bytes": size,
        "pbt_checkpoint": str(companion.resolve()),
        "experiment_name": algo.experiment_name,
        "created_at": time.time(),
        **metadata,
    }
    atomic_yaml(companion, record)
    return record
