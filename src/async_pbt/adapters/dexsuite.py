# Copyright (c) 2026, LCK-Andy.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional legacy Dexsuite geometric scoring, without simulator dependencies."""

import json
import math


def comparison_condition(condition):
    """Shared accumulator/PBT identity based on applied ADR, not scheduler bookkeeping.

    Native ADR leaves physical parameters unchanged below its update threshold.
    A nonempty actual-parameter mapping therefore supersedes the informational
    scheduler fraction. Missing/empty/malformed stamps keep the fraction, failing
    closed rather than assuming unknown physical settings are equivalent.
    """
    result = dict(condition)
    actual = result.get("adr_parameters")
    if isinstance(actual, str):
        try:
            actual = json.loads(actual)
        except (ValueError, TypeError):
            actual = None
    if isinstance(actual, dict) and actual:
        result.pop("adr_fraction", None)
    return result


class DexsuiteEpisodes:
    info_key = "dexpbt"
    protocol = "training_conditions_fixed_definition_v1"

    def parse(self, group, condition_hook):
        n = int(group["completed_episodes"])
        if n != group["completed_episodes"]:
            raise ValueError("nonintegral episode count")
        condition = comparison_condition(condition_hook(group["condition"]))
        required = {"curriculum_tolerance", "position_tolerance", "rotation_tolerance", "contact_threshold"}
        if "adr_fraction" in condition or not condition.get("adr_parameters"):
            required.add("adr_fraction")
        if not required.issubset(condition):
            raise ValueError("missing condition")
        for name in required:
            condition[name] = float(condition[name])
        if not all(math.isfinite(condition[name]) for name in required):
            raise ValueError("nonfinite condition")
        values = {
            k: float(group[k])
            for k in ("success_count", "position_error_sum", "rotation_error_sum", "good_contact_fraction_sum")
        }
        if n <= 0 or not all(math.isfinite(v) and v >= 0 for v in values.values()):
            raise ValueError("invalid statistics")
        if values["success_count"] > n or values["good_contact_fraction_sum"] > n:
            raise ValueError("invalid count")
        return condition, {"completed_episodes": n, **values}

    def aggregate(self, condition, batches, cfg):
        group = {
            "condition": condition,
            "protocol": self.protocol,
            **{
                name: sum(batch[name] for batch in batches)
                for name in (
                    "completed_episodes",
                    "success_count",
                    "position_error_sum",
                    "rotation_error_sum",
                    "good_contact_fraction_sum",
                )
            },
            "created_at": min(batch["created_at"] for batch in batches),
            "start_frame": min(batch["start_frame"] for batch in batches),
            "end_frame": max(batch["end_frame"] for batch in batches),
        }
        n = group["completed_episodes"]
        pos, rot = group["position_error_sum"] / n, group["rotation_error_sum"] / n
        # Fixed, reward-independent geometric progress; contact remains diagnostic only.
        group["success_rate"] = group["success_count"] / n
        group["progress"] = math.exp(-pos / cfg.position_error_scale) * max(0.0, 1 - rot / math.pi)
        # Keep the aggregate schema, plus sufficient evidence to age individual batches
        # at comparison time. No timestamps are refreshed by publication/deserialization.
        group["batches"] = [{k: v for k, v in batch.items() if k not in {"condition", "protocol"}} for batch in batches]
        return group

    def validate(self, group, check_count):
        n = group["completed_episodes"]
        for key in ("success_count", "position_error_sum", "rotation_error_sum", "good_contact_fraction_sum"):
            if type(group[key]) not in (int, float) or not math.isfinite(group[key]) or group[key] < 0:
                return False
        if group["success_count"] > n or group["good_contact_fraction_sum"] > n:
            return False
        if check_count and any(
            type(group[key]) not in (int, float) or not math.isfinite(group[key]) or not 0 <= group[key] <= 1
            for key in ("success_rate", "progress")
        ):
            return False
        return True
