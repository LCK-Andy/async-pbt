"""Injectable completed-episode definitions; no trainer or tensor dependencies.

An objective supplies ``info_key``, ``protocol``, ``parse(group, condition_hook)``,
``aggregate(condition, batches, cfg)``, and ``validate(group, check_count)``.
Condition hooks return a JSON-serializable dictionary identifying comparable
conditions. They must not merge genuinely different physical/evaluation settings.
"""

import json
import math


def exact_condition(condition):
    """Copy a finite JSON condition stamp without rounding or dropping fields."""
    if not isinstance(condition, dict):
        raise ValueError("condition must be a dictionary")
    return json.loads(json.dumps(condition, sort_keys=True, allow_nan=False))


class CompletedEpisodes:
    """Success-first scoring with completed raw return as the zero-success fallback.

    Input groups contain condition, completed_episodes, success_count, return_sum.
    Return-only selection is an explicit PbtCfg(objective='return') choice.
    Return units are caller-owned; configure progress_weight/threshold_abs accordingly.
    """

    info_key = "async_pbt"
    protocol = "completed_episodes_v1"

    def parse(self, group, condition_hook):
        condition = condition_hook(group["condition"])
        n = group["completed_episodes"]
        values = {key: float(group[key]) for key in ("success_count", "return_sum")}
        if type(n) is not int or n <= 0 or not all(math.isfinite(v) for v in values.values()):
            raise ValueError("invalid completed episode statistics")
        if not 0 <= values["success_count"] <= n or int(values["success_count"]) != values["success_count"]:
            raise ValueError("invalid success count")
        return condition, {"completed_episodes": n, **values}

    def aggregate(self, condition, batches, cfg):
        group = {
            "condition": condition,
            "protocol": self.protocol,
            **{
                key: sum(batch[key] for batch in batches)
                for key in ("completed_episodes", "success_count", "return_sum")
            },
            "created_at": min(batch["created_at"] for batch in batches),
            "start_frame": min(batch["start_frame"] for batch in batches),
            "end_frame": max(batch["end_frame"] for batch in batches),
        }
        group["success_rate"] = group["success_count"] / group["completed_episodes"]
        group["progress"] = group["mean_return"] = group["return_sum"] / group["completed_episodes"]
        group["batches"] = [{k: v for k, v in batch.items() if k not in {"condition", "protocol"}} for batch in batches]
        return group

    def validate(self, group, check_count):
        n = group["completed_episodes"]
        if (
            any(
                type(group[k]) not in (int, float) or not math.isfinite(group[k])
                for k in ("success_count", "return_sum")
            )
            or not 0 <= group["success_count"] <= n
            or int(group["success_count"]) != group["success_count"]
        ):
            return False
        if check_count:
            return (
                type(group["success_rate"]) in (int, float)
                and 0 <= group["success_rate"] <= 1
                and type(group["progress"]) in (int, float)
                and math.isfinite(group["progress"])
            )
        return True


def objective_for(cfg):
    if cfg.objective == "dexpbt":
        from .adapters.dexsuite import DexsuiteEpisodes

        return DexsuiteEpisodes()
    return CompletedEpisodes()
