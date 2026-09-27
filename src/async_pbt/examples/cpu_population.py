"""Train independent RL-Games PPO members on a tiny real CPU control task.

Quickstart (install async-pbt with its RL-Games extra first)::

    python -m async_pbt.examples.cpu_population --members 2 --smoke --workspace /tmp/pbt-cpu

Omit --smoke for 80 epochs/member, or specify --epochs. The four environments
per member use a 16-step horizon, minibatches of 64, and a 32x32 MLP. A bounded
continuous action moves a point toward an observed target. Rewards and PBT
scores come from actual completed episodes; no fixture scores are used here.
Short runs demonstrate execution, not guaranteed learning or exploitation.

The workspace must be new/empty. Member logs, PPO checkpoints and shared PBT
publications are retained there. One process per member, no simulator, GPU,
Ray, or external services. --timeout bounds the whole population and terminates
all children on failure. Internal --member launches use the same executable
and entrypoint after the PBT observer's real os.execv replacement.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--members", type=int, default=2)
    result.add_argument("--workspace", type=Path, required=True)
    result.add_argument("--smoke", action="store_true")
    result.add_argument("--epochs", type=int, default=None)
    result.add_argument("--timeout", type=float, default=120)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--member", type=int, default=None, help=argparse.SUPPRESS)
    result.add_argument("--checkpoint", default=None, help=argparse.SUPPRESS)
    result.add_argument("--pbt-resume", default=None, help=argparse.SUPPRESS)
    return result


def make_params(args) -> dict:
    """Return ordinary RL-Games configuration plus the public PBT configuration."""
    from async_pbt.integrations.rl_games.runtime import PREFIX

    return {
        "params": {
            "seed": args.seed,
            "torch_threads": 1,
            "algo": {"name": "a2c_continuous"},
            "model": {"name": "continuous_a2c_logstd"},
            "network": {
                "name": "actor_critic",
                "separate": False,
                "space": {
                    "continuous": {
                        "mu_activation": "None",
                        "sigma_activation": "None",
                        "mu_init": {"name": "default"},
                        "sigma_init": {"name": "const_initializer", "val": -0.7},
                        "fixed_sigma": True,
                    }
                },
                "mlp": {
                    "units": [32, 32],
                    "activation": "elu",
                    "initializer": {"name": "default"},
                    "regularizer": {"name": "None"},
                },
            },
            "config": {
                "name": "cpu_target",
                "full_experiment_name": f"member_{args.member:03d}",
                "train_dir": str(args.workspace),
                "env_name": "async_pbt_cpu_target",
                "env_config": {"seed": args.seed},
                "device": "cpu",
                "device_name": "cpu",
                "multi_gpu": False,
                "torch_compile": False,
                "mixed_precision": False,
                "num_actors": 4,
                "horizon_length": 16,
                "minibatch_size": 64,
                "mini_epochs": 2,
                "max_epochs": args.epochs,
                "max_frames": -1,
                "learning_rate": 0.003,
                "lr_schedule": "constant",
                "kl_threshold": 0.02,
                "grad_norm": 1.0,
                "entropy_coef": 0.0,
                "truncate_grads": True,
                "gamma": 0.95,
                "tau": 0.95,
                "e_clip": 0.2,
                "clip_value": True,
                "critic_coef": 1.0,
                "bounds_loss_coef": 0.0,
                "normalize_input": True,
                "normalize_value": True,
                "normalize_advantage": True,
                "reward_shaper": {"scale_value": 1.0},
                "score_to_win": 1e9,
                "save_frequency": 0,
                "save_best_after": 0,
                "print_stats": True,
            },
        },
        "pbt": {
            "enabled": True,
            "workspace": "pbt",
            "policy_idx": args.member,
            "num_policies": args.members,
            "objective": "return",
            "interval_steps": 64,
            "min_completed_episodes": 8,
            "warmup_steps": 128,
            "adaptation_steps": 128,
            "max_score_age_seconds": 120.0,
            "max_frame_lag": 4096,
            "threshold_abs": 0.1,
            "threshold_std": 0.0,
            "initial_diversity": True,
            "mutation_rate": 1.0,
            "change_range": (1.2, 1.2),
            "mutation": {PREFIX + "learning_rate": "mutate_float"},
            "mutation_bounds": {PREFIX + "learning_rate": (0.0001, 0.01)},
        },
    }


def make_environment(num_actors: int, seed: int):
    """Build a vectorized CPU target-reaching task implementing RL-Games IVecEnv.

    Episodes last 16 steps. Actions are velocities in [-1, 1], positions move
    by 0.15*action, and reward is 1 - squared target distance. Targets are
    sampled uniformly in [-0.8, 0.8]. Success means final distance < 0.15.
    """
    import numpy as np
    import torch
    from rl_games.common.gym_compat import gym
    from rl_games.common.ivecenv import IVecEnv

    class TargetEnv(IVecEnv):
        def __init__(self):
            self.num_envs = num_actors
            self.rng = np.random.default_rng(seed)
            self.position = np.zeros(num_actors, dtype=np.float32)
            self.target = np.zeros(num_actors, dtype=np.float32)
            self.returns = np.zeros(num_actors, dtype=np.float32)
            self.steps = 0
            self.observation_space = gym.spaces.Box(-2.0, 2.0, (3,), dtype=np.float32)
            self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

        def _obs(self):
            return torch.from_numpy(
                np.stack((self.position, self.target, np.full(num_actors, self.steps / 16, dtype=np.float32)), axis=1)
            )

        def reset(self):
            self.position.fill(0)
            self.target[:] = self.rng.uniform(-0.8, 0.8, num_actors)
            self.returns.fill(0)
            self.steps = 0
            return self._obs()

        def step(self, actions):
            if isinstance(actions, torch.Tensor):
                actions = actions.detach().cpu().numpy()
            self.position[:] = np.clip(self.position + 0.15 * np.clip(actions[:, 0], -1, 1), -1.5, 1.5)
            self.steps += 1
            errors = np.abs(self.position - self.target)
            rewards = (1.0 - errors**2).astype(np.float32)
            self.returns += rewards
            done = self.steps == 16
            infos = {}
            if done:
                infos["async_pbt"] = {
                    "schema_version": 1,
                    "protocol": "completed_episodes_v1",
                    "groups": [
                        {
                            "condition": {
                                "task": "cpu-target-v1",
                                "episode_steps": 16,
                                "action_scale": 0.15,
                                "target_extent": 0.8,
                                "success_distance": 0.15,
                            },
                            "completed_episodes": num_actors,
                            "success_count": int(np.count_nonzero(errors < 0.15)),
                            "return_sum": float(self.returns.sum()),
                        }
                    ],
                }
                observation = self.reset()
            else:
                observation = self._obs()
            return observation, torch.from_numpy(rewards), torch.full((num_actors,), done), infos

        def get_env_info(self):
            return {
                "observation_space": self.observation_space,
                "action_space": self.action_space,
                "agents": 1,
                "value_size": 1,
            }

        def get_env_state(self):
            return {"rng": self.rng.bit_generator.state}

        def set_env_state(self, state):
            # PPO resets trajectories on resume; retain the environment's random stream.
            if state is not None:
                self.rng.bit_generator.state = state["rng"]

    return TargetEnv()


def run_member(args, *, entrypoint=None, configure=None, env_factory=None, observers_factory=None):
    """Train via the extracted observer/runtime; keyword hooks are also useful for tests.

    No hook changes PBT itself. Tests may instrument public callbacks or supply
    a test environment, but the CLI always uses actual target-task evidence.
    """
    import torch
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    from async_pbt.integrations.rl_games import MultiObserver, PbtAlgoObserver, initialize_population, runtime

    torch.set_num_threads(1)
    params = make_params(args)
    if configure:
        configure(params)
    pbt_overrides, param_overrides, _ = runtime.split_overrides(sys.argv[1:])
    runtime.apply_overrides(params, {f"pbt.{key}": value for key, value in pbt_overrides.items()})
    metadata = runtime.resume_metadata(args.checkpoint, args.pbt_resume) if args.checkpoint else None
    if metadata:
        if metadata.get("policy_idx") != args.member:
            raise ValueError("Resume metadata belongs to another member")
        runtime.apply_overrides(params, metadata["params"])
    runtime.apply_overrides(params, param_overrides)
    args.pbt_resume_metadata = metadata
    args.original_argv = runtime.resolved_seed_argv(
        [str(Path(entrypoint or __file__).resolve()), *sys.argv[1:]], args.seed
    )
    args.process_started_at = time.time()
    initialize_population(params, resumed=bool(args.checkpoint))
    factory = env_factory or make_environment
    vecenv.register("AsyncPbtCpu", lambda config_name, num_actors, **kw: factory(num_actors, args.seed))
    env_configurations.register(
        "async_pbt_cpu_target",
        {
            "vecenv_type": "AsyncPbtCpu",
            "env_creator": lambda **kw: factory(4, args.seed),
        },
    )
    from async_pbt.integrations.rl_games.best_checkpoint import BestCheckpointObserver

    pbt = PbtAlgoObserver(params, args)
    best = BestCheckpointObserver(metadata, args.workspace / "pbt" / f"{args.member:03d}" / "best")
    observers = observers_factory(pbt, best, params) if observers_factory else [best, pbt]
    runner = Runner(MultiObserver(observers))
    runner.load(params)
    runner.reset()
    try:
        runner.run({"train": True, "play": False, "checkpoint": args.checkpoint, "sigma": None})
    finally:
        if hasattr(pbt, "algo"):
            pbt.algo.writer.close()
    print(f"[cpu-example] member={args.member} complete frame={pbt.algo.frame}", flush=True)


def supervise(commands: list[list[str]], workspace: Path, timeout: float):
    """Run real subprocesses with per-member logs and bounded, whole-group cleanup."""
    children = []
    streams = []
    previous_handlers = {}

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Population interrupted by signal {signum}")

    def stop_children():
        for process in children:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 5
        for process in children:
            try:
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, interrupted)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        for index, command in enumerate(commands):
            stream = (workspace / f"member_{index:03d}.log").open("w")
            streams.append(stream)
            children.append(
                subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            )
        deadline = time.monotonic() + timeout
        while True:
            codes = [process.poll() for process in children]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"Population member failed ({codes}); inspect {workspace}/member_*.log")
            if all(code == 0 for code in codes):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Population exceeded {timeout}s; inspect {workspace}/member_*.log")
            time.sleep(0.05)
    finally:
        stop_children()
        for stream in streams:
            stream.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def main():
    from async_pbt.integrations.rl_games.runtime import split_overrides

    _, _, remaining = split_overrides(sys.argv[1:])
    args = parser().parse_args(remaining)
    args.workspace = args.workspace.expanduser().resolve()
    args.epochs = args.epochs if args.epochs is not None else (8 if args.smoke else 80)
    if args.members < 1 or args.epochs < 1 or args.timeout <= 0:
        raise ValueError("members, epochs, and timeout must be positive")
    if args.member is not None:
        if not 0 <= args.member < args.members:
            raise ValueError("member index must be inside the population")
        run_member(args)
        return
    if args.checkpoint or args.pbt_resume:
        raise ValueError("Population starts fresh; checkpoint options are member-only")
    if args.workspace.exists() and any(args.workspace.iterdir()):
        raise ValueError(f"Refusing a populated workspace: {args.workspace}")
    args.workspace.mkdir(parents=True, exist_ok=True)
    commands = [
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--member",
            str(index),
            "--members",
            str(args.members),
            "--epochs",
            str(args.epochs),
            "--seed",
            str(args.seed + index),
            "--workspace",
            str(args.workspace),
        ]
        for index in range(args.members)
    ]
    # Preserve public runtime overrides when entering each independent member.
    _, _, kept = split_overrides(sys.argv[1:])
    overrides = [arg for arg in sys.argv[1:] if arg not in kept]
    commands = [command + overrides for command in commands]
    print(
        f"Training {args.members} real PPO CPU members for {args.epochs} epochs; logs in {args.workspace}", flush=True
    )
    supervise(commands, args.workspace, args.timeout)
    print("Population complete. Short runs are execution checks, not proof of acquisition or donor replacement.")


if __name__ == "__main__":
    main()
