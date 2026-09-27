"""Real bounded subprocess tests; requires the optional RL-Games CPU dependencies."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("rl_games")

from async_pbt.examples.cpu_population import supervise
from async_pbt.integrations.rl_games.runtime import PREFIX

FIXTURE = Path(__file__).with_name("fixture_member.py")


def read_yaml(path):
    return yaml.safe_load(path.read_text())


def run_cli(arguments, timeout=100):
    """Bound the supervisor too, forwarding SIGTERM so it cleans up its children."""
    process = subprocess.Popen(
        [sys.executable, "-m", "async_pbt.examples.cpu_population", *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
    )
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout=5)
        raise
    assert process.returncode == 0, stdout
    return stdout


def test_real_cpu_learning_smoke(tmp_path):
    workspace = tmp_path / "learning"
    output = run_cli(["--members", "2", "--smoke", "--workspace", str(workspace), "--timeout", "80"])
    assert "Population complete" in output
    for member in range(2):
        final = read_yaml(workspace / "pbt" / f"{member:03d}" / "final.yaml")
        assert final["frame"] == 512
        assert final["epoch"] == 8
        publications = [read_yaml(path) for path in (workspace / "pbt" / f"{member:03d}").glob("*.yaml")]
        groups = [group for publication in publications for group in publication["evaluations"].values()]
        assert groups and all(g["condition"]["task"] == "cpu-target-v1" for g in groups)
        assert all(g["completed_episodes"] >= 8 for g in groups)
        assert all(g["mean_return"] <= 16.0001 for g in groups)
        assert "DETERMINISTIC_TEST_FIXTURE" not in (workspace / f"member_{member:03d}.log").read_text()


def test_real_exec_replacement_preserves_recipient_and_optimizer(tmp_path):
    """Fixed fixture scores ensure donor selection, not a claim of policy acquisition."""
    commands = [
        [
            sys.executable,
            str(FIXTURE),
            "--member",
            str(member),
            "--members",
            "2",
            "--workspace",
            str(tmp_path),
            "--epochs",
            "7",
            "--seed",
            str(42 + member),
        ]
        for member in range(2)
    ]
    supervise(commands, tmp_path, timeout=100)
    events = [json.loads(line) for line in (tmp_path / "events_001.jsonl").read_text().splitlines()]
    boots = [event for event in events if event["event"] == "boot"]
    assert len(boots) == 2
    assert boots[0]["pid"] == boots[1]["pid"], "exec replaces the process without changing its PID"
    assert boots[0]["boot"] != boots[1]["boot"], "entrypoint must execute anew"
    assert boots[0]["checkpoint"] is None and boots[1]["checkpoint"]
    (restored,) = [event for event in events if event["event"] == "restored"]
    assert restored["frame"] == restored["recipient_frame"] == 192
    assert restored["epoch"] == restored["recipient_epoch"] == 3
    assert restored["donor_frame"] == 128
    assert restored["model_equal"]
    assert restored["optimizer_nonempty"] and restored["optimizer_state_equal"]
    assert restored["evidence"] == restored["metadata_evidence"] == {}
    assert restored["fresh_episodes"] == 0
    restart = read_yaml(tmp_path / "pbt" / "001" / "restart" / "checkpoint.yaml")
    donor = read_yaml(tmp_path / "pbt" / "000" / "000000000002.yaml")
    assert restart["donor_policy_idx"] == 0
    assert restart["last_exploit_frame"] == 192
    assert not restart["objective_valid"]
    rate = restart["params"][PREFIX + "learning_rate"]
    donor_rate = donor["params"][PREFIX + "learning_rate"]
    assert rate != donor_rate
    assert rate / donor_rate == pytest.approx(1.2) or donor_rate / rate == pytest.approx(1.2)
    assert restored["learning_rate"] == pytest.approx(rate)
    assert restored["optimizer_lrs"] == pytest.approx([rate])
    first_fresh = read_yaml(tmp_path / "pbt" / "001" / "000000000004.yaml")
    assert first_fresh["frame"] == 256
    assert not first_fresh["objective_valid"], "donor/old recipient episodes cannot count after restore"
    assert first_fresh["evaluation_diagnostics"]["fresh_episodes"] == 4
    second_fresh = read_yaml(tmp_path / "pbt" / "001" / "000000000005.yaml")
    assert second_fresh["objective_valid"]
    assert second_fresh["evaluation_diagnostics"]["fresh_episodes"] == 8
    assert all(g["start_frame"] > 192 for g in second_fresh["evaluations"].values())
    resumed_updates = [e["frame"] for e in events if e["event"] == "updated" and e["boot"] == boots[1]["boot"]]
    assert resumed_updates == [256, 320, 384, 448]
    for member in range(2):
        assert read_yaml(tmp_path / "pbt" / f"{member:03d}" / "final.yaml")["frame"] == 448
    history_dir = tmp_path / "pbt" / "001" / "best"
    history = json.loads((history_dir / "best_history.json").read_text())
    assert len(history["branches"]) == 2
    assert history["branches"]["1"]["last_exploit_frame"] == 192
    branch_bests = [branch["best"] for branch in history["branches"].values()]
    assert all(best is not None for best in branch_bests)
    assert history["historical_best"]["score"] == max(best["score"] for best in branch_bests)
    assert (history_dir / "historical_best.pth").resolve() == (
        history_dir / history["historical_best"]["checkpoint"]
    ).resolve()
    assert (tmp_path / "member_001" / "nn" / "cpu_target.pth").resolve() == (
        history_dir / "historical_best.pth"
    ).resolve()
    log = (tmp_path / "member_001.log").read_text()
    assert "[pbt-replacement]" in log and "exploits 0 at recipient frame 192" in log
    # Reopening a completed recipient runs the guarded native restore but no PPO update.
    initial_event_count = len(events)
    resume = commands[1] + ["--checkpoint", str(tmp_path / "pbt" / "001" / "final.pth")]
    supervise([resume], tmp_path, timeout=60)
    new_events = [json.loads(line) for line in (tmp_path / "events_001.jsonl").read_text().splitlines()][
        initial_event_count:
    ]
    assert not [e for e in new_events if e["event"] == "updated" and e["frame"] > 448]
    assert read_yaml(tmp_path / "pbt" / "001" / "final.yaml")["frame"] == 448


def test_supervisor_timeout_reaps_children(tmp_path):
    pidfile = tmp_path / "child.pid"
    command = [
        sys.executable,
        "-c",
        (f"import os,pathlib,time; pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(60)"),
    ]
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        supervise([command], tmp_path, timeout=0.5)
    assert time.monotonic() - started < 10
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
