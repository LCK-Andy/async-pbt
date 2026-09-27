# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Modifications Copyright (c) 2026, LCK-Andy.
# SPDX-License-Identifier: BSD-3-Clause
"""RL-Games full-state checkpoint publication boundary."""

import os
import time
from pathlib import Path
from ...pbt_utils import atomic_yaml
from .runtime import effective_params


def save_pbt_checkpoint(workspace_dir, curr_policy_score, curr_iter, algo, params, **metadata):
    """Publish weights first, then an atomic metadata commit marker."""
    import torch

    root = Path(workspace_dir)
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / ("final.pth" if metadata.get("terminal") else f"{curr_iter:012d}.pth")
    companion = checkpoint.with_suffix(".yaml")
    temporary = checkpoint.with_suffix(".pth.tmp")
    torch.save(algo.get_full_state_weights(), temporary)
    os.replace(temporary, checkpoint)
    record = {
        "schema_version": 2,
        "iteration": int(curr_iter),
        "true_objective": float(curr_policy_score),
        "frame": int(algo.frame),
        "epoch": int(algo.epoch_num),
        "params": effective_params(algo, params),
        "checkpoint": str(checkpoint.resolve()),
        "pbt_checkpoint": str(companion.resolve()),
        "experiment_name": algo.experiment_name,
        "created_at": time.time(),
        **metadata,
    }
    atomic_yaml(companion, record)
    return record
