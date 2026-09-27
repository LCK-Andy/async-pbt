"""Deterministic orchestration fixture, NOT a learning-performance example.

Real PPO updates and real observer/os.execv run in two OS processes. Only the
completed-episode SELECTION scores are fixed (100 vs 0), and rendezvous ensure
unequal donor/recipient ages. Training rewards remain the real target rewards.
"""

import json
import os
import sys
import time
import uuid

import torch
from rl_games.common.algo_observer import AlgoObserver

from async_pbt.examples.cpu_population import make_environment, parser, run_member
from async_pbt.integrations.rl_games.runtime import split_overrides


def wait_for(predicate, message):
    deadline = time.monotonic() + 45
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(message)
        time.sleep(0.02)


def equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_tree(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_tree(a, b) for a, b in zip(left, right))
    return left == right


def main():
    _, _, remaining = split_overrides(sys.argv[1:])
    args = parser().parse_args(remaining)
    args.workspace = args.workspace.resolve()
    boot = uuid.uuid4().hex
    events = args.workspace / f"events_{args.member:03d}.jsonl"

    def record(event, **fields):
        with events.open("a") as stream:
            stream.write(json.dumps({"event": event, "pid": os.getpid(), "boot": boot, **fields}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    record("boot", checkpoint=args.checkpoint)

    def configure(params):
        params["pbt"].update(initial_diversity=False, warmup_steps=192, adaptation_steps=0, progress_weight=1.0)
        # Prevent a second replacement while checking fresh evidence after restart.
        if args.checkpoint:
            params["pbt"]["adaptation_steps"] = 10000

    def env_factory(num_actors, seed):
        env = make_environment(num_actors, seed)
        real_step = env.step

        def step(actions):
            obs, rewards, done, infos = real_step(actions)
            for group in infos.get("async_pbt", {}).get("groups", []):
                group["condition"] = {"task": "DETERMINISTIC_TEST_FIXTURE_NOT_LEARNING"}
                group["success_count"] = 0
                group["return_sum"] = float(group["completed_episodes"] * (100 if args.member == 0 else 0))
            return obs, rewards, done, infos

        env.step = step
        return env

    class Before(AlgoObserver):
        def after_init(self, algo):
            self.algo = algo

        def after_print_stats(self, *unused):
            if args.member == 1 and not args.checkpoint and self.algo.frame == 192:
                wait_for(lambda: (args.workspace / "donor_ready").exists(), "donor publication missing")

    class Audit(AlgoObserver):
        def __init__(self, pbt):
            self.pbt = pbt

        def after_init(self, algo):
            self.algo = algo
            native = algo.restore

            def restore(checkpoint, *positional, **keywords):
                donor = torch.load(checkpoint, map_location="cpu", weights_only=False)
                result = native(checkpoint, *positional, **keywords)
                live = algo.get_full_state_weights()
                metadata = args.pbt_resume_metadata
                record(
                    "restored",
                    frame=int(algo.frame),
                    epoch=int(algo.epoch_num),
                    donor_frame=int(donor["frame"]),
                    recipient_frame=metadata.get("recipient_frame", metadata["frame"]),
                    recipient_epoch=metadata.get("recipient_epoch", metadata["epoch"]),
                    model_equal=equal_tree(donor["model"], live["model"]),
                    optimizer_state_equal=equal_tree(donor["optimizer"]["state"], live["optimizer"]["state"]),
                    optimizer_nonempty=bool(live["optimizer"]["state"]),
                    learning_rate=float(algo.last_lr),
                    optimizer_lrs=[float(g["lr"]) for g in algo.optimizer.param_groups],
                    evidence=self.pbt.window.ready(self.pbt.cfg, int(algo.frame)),
                    metadata_evidence=metadata["evaluations"],
                    fresh_episodes=self.pbt.window.diagnostics.get("fresh_episodes"),
                )
                (args.workspace / "recipient_restored").touch()
                return result

            algo.restore = restore

        def after_print_stats(self, *unused):
            record(
                "updated",
                frame=int(self.algo.frame),
                epoch=int(self.algo.epoch_num),
                fresh_episodes=self.pbt.window.diagnostics.get("fresh_episodes"),
                evidence_reason=self.pbt.window.diagnostics.get("reason"),
            )
            if args.member == 0 and self.algo.frame == 128:
                (args.workspace / "donor_ready").touch()
                wait_for(lambda: (args.workspace / "recipient_restored").exists(), "recipient never exec-restored")

    run_member(
        args,
        entrypoint=__file__,
        configure=configure,
        env_factory=env_factory,
        observers_factory=lambda pbt, best, params: [Before(), best, pbt, Audit(pbt)],
    )
    record("finished")


if __name__ == "__main__":
    main()
