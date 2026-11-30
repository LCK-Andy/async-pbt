"""Generic completed-episode boundaries and optional-dependency isolation."""

import copy
import subprocess
import sys
import types

import pytest
from test_dexpbt_pbt import FakeAlgo, config

from async_pbt import CompletedEpisodes, EpisodeWindow, PbtCfg, select_donor
from async_pbt.integrations.rl_games import MultiObserver, PbtAlgoObserver


def info(success=0, total_return=-40, count=4, condition=None):
    return {
        "async_pbt": {
            "schema_version": 1,
            "protocol": "completed_episodes_v1",
            "groups": [
                {
                    "condition": condition if condition is not None else {"task": "test-v1", "difficulty": 0.1},
                    "completed_episodes": count,
                    "success_count": success,
                    "return_sum": total_return,
                }
            ],
        }
    }


def record(cfg, success=0, total_return=-40, condition=None):
    window = EpisodeWindow(cfg)
    window.add(info(success, total_return, condition=condition), 100, now=10)
    return {"schema_version": 2, "created_at": 10, "frame": 100, "evaluations": window.ready(cfg, 100, now=10)}


def test_core_import_has_no_optional_framework_or_robotics_dependencies():
    code = """
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'rl_games', 'isaaclab', 'isaaclab_tasks', 'pxr', 'numpy'}:
            raise AssertionError('unexpected optional import: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
import async_pbt
from async_pbt import PbtCfg, EpisodeWindow, select_donor
import async_pbt.pbt_utils
assert not any(k.startswith('async_pbt.integrations') for k in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True)


def test_success_first_and_signed_return_fallback():
    cfg = PbtCfg(min_completed_episodes=4)
    own = record(cfg, success=1, total_return=-1000)
    assert select_donor({1: record(cfg, total_return=100000)}, own, cfg, now=11) is None
    assert select_donor({1: record(cfg, success=4, total_return=-2000)}, own, cfg, now=11) == 1
    own = record(cfg, total_return=-40)
    assert select_donor({1: record(cfg, total_return=-20)}, own, cfg, now=11) == 1
    assert select_donor({1: record(cfg, total_return=-20, condition={"task": "other"})}, own, cfg, now=11) is None


def test_return_only_is_explicit_and_ranks_return_not_success():
    cfg = PbtCfg(objective="return", min_completed_episodes=4)
    own = record(cfg, success=4, total_return=-40)
    assert select_donor({1: record(cfg, success=0, total_return=-20)}, own, cfg, now=11) == 1
    assert (
        select_donor({1: record(cfg, total_return=-20), 2: record(cfg, success=4, total_return=-30)}, own, cfg, now=11)
        == 1
    )


def test_generic_batches_age_without_republishing_or_resetting_their_timestamps():
    cfg = PbtCfg(min_completed_episodes=4, max_score_age_seconds=10)
    window = EpisodeWindow(cfg)
    window.add(info(total_return=-40), 100, now=0)
    window.add(info(total_return=40), 110, now=5)
    initial = window.ready(cfg, 110, now=10)
    assert next(iter(initial.values()))["mean_return"] == 0
    fresh = window.ready(cfg, 110, now=11)
    assert next(iter(fresh.values()))["mean_return"] == 10
    assert next(iter(fresh.values()))["created_at"] == 5
    assert next(iter(initial.values()))["created_at"] == 0
    assert not window.ready(cfg, 110, now=16)


@pytest.mark.parametrize(
    "field,value",
    [
        ("completed_episodes", 1.5),
        ("completed_episodes", True),
        ("success_count", 5),
        ("success_count", -1),
        ("return_sum", float("nan")),
        ("condition", {"task": float("inf")}),
    ],
)
def test_generic_malformed_evidence_is_not_selectable(field, value):
    cfg = PbtCfg(min_completed_episodes=1)
    window = EpisodeWindow(cfg)
    data = info()
    data["async_pbt"]["groups"][0][field] = value
    window.add(data, 100, now=10)
    assert not window.ready(cfg, 100, now=10)


def test_objective_and_condition_hooks_survive_comparison_reaggregation():
    class CustomEpisodes(CompletedEpisodes):
        info_key = "custom"
        protocol = "custom-v1"

        def parse(self, group, condition_hook):
            return super().parse({**group, "return_sum": group["utility"]}, condition_hook)

    objective = CustomEpisodes()
    cfg = PbtCfg(objective="return", min_completed_episodes=4)
    records = {}
    for member, utility in ((0, -40), (1, 40)):
        window = EpisodeWindow(cfg, objective=objective, condition=lambda stamp: {"task": stamp["task"]})
        group = info()["async_pbt"]["groups"][0]
        group["utility"] = utility
        group["condition"]["logging_label"] = member
        window.add({"custom": {"schema_version": 1, "protocol": "custom-v1", "groups": [group]}}, 100, now=10)
        records[member] = {
            "schema_version": 2,
            "created_at": 10,
            "frame": 100,
            "evaluations": window.ready(cfg, 100, now=10),
        }
    assert select_donor(records, records[0], cfg, now=11, objective=objective) == 1
    assert select_donor(records, records[0], cfg, now=11) is None  # incompatible protocol


def test_observer_default_generic_metrics_and_injected_selector(tmp_path):
    settings = config()
    settings["pbt"]["objective"] = "success_return"
    calls = []

    def selector(records, own, cfg, *, diagnostics, objective):
        calls.append(own)
        assert isinstance(objective, CompletedEpisodes)
        diagnostics.update(reason="custom_no_selection", donor=None)

    observer = PbtAlgoObserver(settings, types.SimpleNamespace(original_argv=["train.py"]), selector=selector)
    algo = FakeAlgo(tmp_path, settings, "generic")
    observer.after_init(algo)
    observer.process_infos(info(), [])
    algo.frame, algo.epoch_num = 100, 1
    observer.after_print_stats(100, 1, 0)
    assert len(calls) == 1 and calls[0]["objective_valid"]
    assert next(iter(calls[0]["evaluations"].values()))["mean_return"] == -10


def test_multiobserver_preserves_best_before_pbt_order():
    calls = []
    observers = [
        types.SimpleNamespace(after_print_stats=lambda *args, name=name: calls.append(name))
        for name in ("exploration", "best", "pbt")
    ]
    MultiObserver(observers).after_print_stats(100, 1, 0)
    assert calls == ["exploration", "best", "pbt"]


def test_generic_selection_rejects_malformed_published_batches():
    cfg = PbtCfg(min_completed_episodes=4)
    own = record(cfg)
    for key, value in (("return_sum", float("nan")), ("success_count", 5), ("completed_episodes", 1.5)):
        donor = copy.deepcopy(record(cfg, total_return=10))
        next(iter(donor["evaluations"].values()))["batches"][0][key] = value
        assert select_donor({1: donor}, own, cfg, now=11) is None


def test_native_scheduler_parameter_ownership_without_adaptive_algorithm_attribute():
    from rl_games.algos_torch.a2c_continuous import A2CAgent
    from rl_games.common.schedulers import AdaptiveScheduler, IdentityScheduler

    from async_pbt.integrations.rl_games.runtime import PREFIX, apply_effective_params, effective_params

    # Use native agent type and actual scheduler classes, with only the public
    # fields allocated here; full native constructor/training runs in CPU e2e.
    algo = object.__new__(A2CAgent)
    algo.config = {"learning_rate": 0.001, "kl_threshold": 0.01, "entropy_coef": 0.0, "grad_norm": 1.0}
    algo.last_lr, algo.entropy_coef, algo.grad_norm = 0.0005, 0.0, 1.0
    algo.optimizer = types.SimpleNamespace(param_groups=[{"lr": algo.last_lr}])
    algo.scheduler = IdentityScheduler()
    params = {PREFIX + key: value for key, value in algo.config.items()}
    assert not hasattr(algo, "kl_threshold")
    current = effective_params(algo, params)
    assert current[PREFIX + "kl_threshold"] == 0.01
    assert current[PREFIX + "learning_rate"] == 0.0005
    algo.scheduler = AdaptiveScheduler(kl_threshold=0.03)
    assert effective_params(algo, params)[PREFIX + "kl_threshold"] == 0.03
    apply_effective_params(algo, {PREFIX + "kl_threshold": 0.04, PREFIX + "learning_rate": 0.0002})
    assert algo.scheduler.kl_threshold == algo.kl_threshold == algo.config["kl_threshold"] == 0.04
    assert algo.last_lr == algo.optimizer.param_groups[0]["lr"] == 0.0002


@pytest.mark.parametrize("published", [False, True])
def test_fractional_success_count_is_rejected(published):
    cfg = PbtCfg(min_completed_episodes=4)
    if published:
        own = record(cfg)
        donor = record(cfg, success=4)
        next(iter(donor["evaluations"].values()))["batches"][0]["success_count"] = 3.5
        assert select_donor({1: donor}, own, cfg, now=11) is None
    else:
        window = EpisodeWindow(cfg)
        window.add(info(success=0.5), 100, now=10)
        assert not window.ready(cfg, 100, now=10)


def test_linear_schedule_is_rejected_before_observer_or_restore(tmp_path):
    from async_pbt.integrations.rl_games.runtime import install_restore

    settings = config()
    settings["params"]["config"]["lr_schedule"] = "linear"
    with pytest.raises(ValueError, match="constant/adaptive"):
        PbtAlgoObserver(settings, types.SimpleNamespace(original_argv=["train.py"]))
    algo = FakeAlgo(tmp_path, settings, "linear")
    original = algo.restore
    with pytest.raises(ValueError, match="constant/adaptive"):
        install_restore(algo, {})
    assert algo.restore == original


def test_directory_sets_shared_workspace_not_member_train_dir(tmp_path):
    settings = config()
    settings["pbt"]["directory"] = str(tmp_path / "shared")
    observer = PbtAlgoObserver(settings, types.SimpleNamespace(original_argv=["train.py"]))
    observer.after_init(FakeAlgo(tmp_path / "timestamped_logs", settings, "member"))
    assert observer.curr_policy_dir == str(tmp_path / "shared" / "pbt_workspace" / "000")


@pytest.mark.parametrize("override", [None, 0.0007])
def test_raw_checkpoint_preserves_optimizer_lr_unless_cli_explicit(tmp_path, override):
    import torch

    from async_pbt.integrations.rl_games.runtime import PREFIX

    settings = config()
    source = FakeAlgo(tmp_path, settings, "source")
    source.optimizer.param_groups[0]["lr"] = 0.000123
    source.frame, source.epoch_num = 200, 2
    checkpoint = tmp_path / "raw.pth"
    torch.save(source.get_full_state_weights(), checkpoint)
    argv = ["train.py"]
    if override is not None:
        argv.append(f"params.config.learning_rate={override}")
    args = types.SimpleNamespace(original_argv=argv, checkpoint=str(checkpoint))
    observer = PbtAlgoObserver(settings, args)
    target = FakeAlgo(tmp_path, settings, "target")
    observer.after_init(target)
    with pytest.warns(RuntimeWarning):
        target.restore(checkpoint)
    expected = 0.000123 if override is None else override
    assert target.last_lr == target.optimizer.param_groups[0]["lr"] == expected
    assert target.config["learning_rate"] == expected
    target.frame, target.epoch_num = 300, 3
    observer.after_print_stats(300, 3, 0)
    assert observer.pbt_params[PREFIX + "learning_rate"] == expected
