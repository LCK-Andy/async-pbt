"""Selection diagnostic tests: effect sizes, intervals, and Holm auditing (core only)."""

import json
import time

import pytest

from async_pbt.pbt_cfg import PbtCfg
from async_pbt.pbt_utils import select_donor

NOW = time.time()


def _condition():
    return {"task": "unit-test-v1"}


def _key():
    return json.dumps(_condition(), sort_keys=True)


def _group(success, episodes, return_sum):
    return {
        "protocol": "completed_episodes_v1",
        "condition": _condition(),
        "completed_episodes": episodes,
        "success_count": success,
        "return_sum": return_sum,
        "success_rate": success / episodes,
        "progress": return_sum / episodes,
        "mean_return": return_sum / episodes,
        "created_at": NOW,
        "start_frame": 100,
        "end_frame": 110,
    }


def _record(policy, success, episodes, return_sum):
    return {
        "schema_version": 2,
        "policy_idx": policy,
        "frame": 110,
        "created_at": NOW,
        "evaluations": {_key(): _group(success, episodes, return_sum)},
    }


def _cfg(**overrides):
    values = {
        "objective": "success_return",
        "policy_idx": 0,
        "num_policies": 2,
        "min_completed_episodes": 100,
        "max_frame_lag": 1000,
        "max_score_age_seconds": 3600,
        "threshold_abs": 0.01,
        "threshold_std": 0.2,
    }
    values.update(overrides)
    return PbtCfg(**values)


def test_success_diagnostics_report_effect_interval_and_holm():
    own = _record(0, 100, 200, 200.0)
    donor = _record(1, 150, 200, 300.0)
    diagnostics = {}

    selected = select_donor({0: own, 1: donor}, own, _cfg(), now=NOW, diagnostics=diagnostics)

    assert selected == 1
    assert diagnostics["reason"] == "selected"
    assert diagnostics["comparison_count"] == 1
    comparison = diagnostics["comparisons"][0]
    assert comparison["objective"] == "success"
    assert comparison["effect"] == pytest.approx(0.25)
    assert comparison["p_better"] < 0.01
    assert comparison["ci95"][0] < comparison["effect"] < comparison["ci95"][1]
    assert comparison["p_better_holm"] == pytest.approx(comparison["p_better"])
    assert comparison["holm_significant"] is True
    assert diagnostics["best_p_better"] == pytest.approx(comparison["p_better"])
    assert diagnostics["best_donor"] == 1
    assert diagnostics["holm_significant_pairs"] == 1


def test_worse_donor_is_rejected_and_reported():
    own = _record(0, 100, 200, 200.0)
    donor = _record(1, 60, 200, 120.0)
    diagnostics = {}

    selected = select_donor({0: own, 1: donor}, own, _cfg(), now=NOW, diagnostics=diagnostics)

    assert selected is None
    assert diagnostics["reason"] == "no_sufficient_improvement"
    comparison = diagnostics["comparisons"][0]
    assert comparison["effect"] == pytest.approx(-0.2)
    assert comparison["improves"] is False
    assert comparison["p_better"] > 0.9


def test_return_objective_reports_effect_without_binomial_fields():
    own = _record(0, 100, 200, 200.0)
    donor = _record(1, 100, 200, 260.0)
    diagnostics = {}

    selected = select_donor(
        {0: own, 1: donor}, own, _cfg(objective="return"), now=NOW, diagnostics=diagnostics
    )

    assert selected == 1
    comparison = diagnostics["comparisons"][0]
    assert comparison["objective"] == "return"
    assert comparison["effect"] == pytest.approx(0.3)
    assert comparison["improves"] is True
    assert "p_better" not in comparison


def test_multiple_donors_get_holm_adjusted_p_values():
    own = _record(0, 100, 200, 200.0)
    records = {
        0: own,
        1: _record(1, 150, 200, 300.0),
        2: _record(2, 120, 200, 240.0),
        3: _record(3, 60, 200, 120.0),
    }
    diagnostics = {}

    selected = select_donor(records, own, _cfg(num_policies=4), now=NOW, diagnostics=diagnostics)

    assert selected == 1
    assert diagnostics["comparison_count"] == 3
    with_p = [item for item in diagnostics["comparisons"] if "p_better" in item]
    assert all(item["p_better_holm"] >= item["p_better"] for item in with_p)
    assert diagnostics["holm_significant_pairs"] >= 1
