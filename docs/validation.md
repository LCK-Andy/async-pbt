# Validation and limitations

## Initial release baseline

Local validation uses Linux x86-64, Python **3.12.14**, CPU Torch **2.14.0+cpu**, RL-Games **1.6.5**, NumPy **2.5.3**, Gymnasium **1.3.0**, and PyYAML **6.0.3**. Python package metadata permits additional versions; this is not a claim that all combinations were tested. GitHub Actions exercises Python 3.12 with CPU Torch for the full suite, and Python 3.10–3.13 for the dependency-light core suite plus ruff.

The package is research-grade. No task-acquisition, sample-efficiency, sim-to-real, or superiority claim follows from these checks.

## Checks

The suite now contains **127 tests**, including three real-process end-to-end tests and 15 dependency-light core tests. Seven expected warning occurrences describe legacy mutation-RNG fallback and the limits of raw checkpoints without PBT companion metadata; they are not suppressed or presented as full-fidelity restores.

| Area | Evidence |
|---|---|
| Core isolation | Installed import with Torch, RL-Games, Isaac and NumPy unavailable; no simulator startup |
| Mutation and selection | Bounded mutation, recipient RNG, complete-episode thresholds, freshness and compatible conditions |
| Generic objectives | Success/return and return-only selection, signed returns, protocol validation, malformed counts, injected adapters |
| Checkpoint bookkeeping | Publication metadata, recipient frame accounting, restore behavior, best-generation/ledger recovery |
| Optional exploration | Real Torch policy sampling and optimizer-hook tests |
| CPU learning example | Two genuine RL-Games PPO processes; smoke and 80-epoch runs completed |
| Process replacement | Deterministic test fixture invokes actual `os.execv`, preserving PID while changing process boot identity |
| Inheritance | Donor at frame 128 copied into recipient at frame 192; model and optimizer moments restored; LR mutation applied |
| Fresh evidence after replacement | Zero inherited episodes; first four new episodes ineligible, eight eligible |
| Budget and best history | Recipient finishes its own budget; terminal reopen makes no additional updates; branch history and native best alias retained |
| Process cleanup | Timed-out child process is terminated and reaped |
| Retention and integrity | Cleanup honours referenced records and `keep_back`, removes orphan checkpoints, and leaves `final.pth`/`restart/` alone; SHA-256 and size are verified before restore; YAML/JSON/checkpoint writes use unique temp files, fsync, and atomic replace |
| Observability | Manifest is written once per workspace; JSONL events append and parse |
| Selection diagnostics | Effect, standard error, one-sided p-value, 95% CI, and Holm audit fields; the existing selection decision is unchanged |
| Distribution | Source/wheel metadata checks, bundled license notices, core-only and fresh wheel installations |

The deterministic replacement fixture controls the **selection evidence**, not the PPO task's training rewards. It is a lifecycle test, not evidence that a learned population naturally produces those score differences. Ordinary learning examples use actual completed-episode measurements and do not guarantee a replacement during a short run.

## Reproduce

After installing the CPU dependencies and development extras documented in the README:

```bash
python -m pytest -q
python -m pytest -q tests/core
python -m ruff check src tests
python -m async_pbt.examples.cpu_population --members 2 --smoke --workspace ./runs/smoke
python -m async_pbt.examples.cpu_population --members 2 --workspace ./runs/learning
python -m pip install build twine
python -m build
python -m twine check dist/*
```

Use new workspaces for the two example runs. The full suite includes real-process tests; it is more than a mocked tournament check.

## Not certified

- A newly wired Isaac Lab task, robotics policy, simulator version, or physics backend.
- Windows process supervision: the CPU launcher uses POSIX process groups and signals.
- Cloud object stores or arbitrary shared-filesystem consistency semantics.
- Bitwise deterministic simulator/trainer resume.
- Linear learning-rate/entropy schedules; the initial integration rejects them.
- General distributed PPO within each member, cluster scheduling, automatic crash recovery, reward-weight evolution, PB2, or other trainer libraries.

## Learning-performance evaluation

To claim benefit, compare fixed-hyperparameter PPO, independently diverse PPO without exploitation, and PBT under matched total environment interactions. Report hardware, wall-clock time, and held-out task metrics. Repeat whole population experiments: members exchange state and cannot be treated as independent statistical replications. Keep online selection scores separate from held-out evaluation results.
