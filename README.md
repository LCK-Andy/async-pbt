# async-pbt

Asynchronous population-based training for **RL-Games**, with checkpoint inheritance, bounded hyperparameter mutation, and auditable selection.

`async-pbt` extracts training infrastructure developed for dexterous-manipulation experiments into a small standalone package. It is **research-grade software**, not an exact [DexPBT](docs/references.md) paper reproduction, a cluster scheduler, or evidence that PBT outperforms independent training.

PBT itself is not a new idea, and this package does not claim it as one. See [related work and references](docs/references.md) for the lineage and citations.

## What it does

- Runs independent training processes against a shared population workspace.
- Compares completed-episode evidence with freshness and condition-compatibility checks.
- Copies a selected donor's training checkpoint and restarts the recipient process.
- Preserves recipient progress and mutation RNG while inheriting donor training state.
- Applies bounded mutations to supported PPO hyperparameters.
- Retains historical best checkpoints and donor-lineage records.
- Writes a population manifest, per-member JSONL events, and SHA-256 checkpoint
  integrity records for reproducibility and audit.
- Offers optional bounded Gaussian exploration for compatible RL-Games policies.

The core imports without Isaac Sim, Torch, or RL-Games. Training integration is optional. Robot assets, simulator tasks, pretrained checkpoints, and remote deployment scripts are not included.

## Related work and references

Population-based training is not a new idea, and this package does not claim it as one. The main lineage is:

| Work | Relationship |
| --- | --- |
| **PBT** — Jaderberg et al., 2017 | The foundational exploit/explore population-training method. |
| **Generalized PBT** — Li et al., 2019 | A broader population-management framework; background, not a dependency. |
| **PB2** — Parker-Holder et al., 2020 | A bandit-based alternative; explicitly not implemented here. |
| **DexPBT** — Petrenko et al., 2023 | The closest published system for PBT in dexterous manipulation; not an exact reproduction. |

The extracted integration also derives from the LEAP Hand / Isaac Lab PBT code and targets RL-Games 1.6.5. Full citations, DOIs, and BibTeX are in [references](docs/references.md). The contribution here is the standalone, auditable asynchronous restart and publication infrastructure, plus its documented boundaries — not the PBT algorithm itself.

## Install

Use a fresh Python 3.12 environment. For a CPU-only setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'async-pbt[rl-games,examples] @ git+https://github.com/LCK-Andy/async-pbt.git@v0.1.0'
```

This release is distributed through GitHub, **not PyPI**. The initial trainer integration targets RL-Games 1.6.5. See [validation](docs/validation.md) for the combinations actually checked.

For development from a clone:

```bash
python -m pip install -e '.[rl-games,examples,test]'
python -m pytest -q
```

## Run a CPU population

```bash
python -m async_pbt.examples.cpu_population \
  --members 2 --smoke --workspace ./runs/cpu-smoke
```

The example uses a small continuous-control task, real PPO updates, and separate CPU processes. It needs no simulator, GPU, or Ray. Use a new workspace for an independent experiment. A short learning run is an execution check: it does not guarantee exploitation will occur or establish learning quality. Automated end-to-end tests use a separately identified deterministic selection fixture to exercise actual process replacement.

## Architecture

The package separates population configuration, mutation, and episode evidence from RL-Games observers and checkpoint restoration. An environment supplies completed-episode summaries; a trainer supplies the model, optimizer, progress counters, and restart entrypoint.

- [Configuration and episode evidence](docs/configuration.md)
- [Checkpoint and restart semantics](docs/checkpoints.md)
- [Manifest, events, and selection diagnostics](docs/observability.md)
- [Related work and references](docs/references.md)
- [Isaac Lab integration and extraction boundaries](docs/isaaclab.md)
- [Validation and limitations](docs/validation.md)
- [Source provenance](docs/provenance.md)

## Important boundaries

- One writer per member; all members need a trusted shared filesystem with the required atomic replacement semantics.
- Checkpoints can contain executable pickle data. **Load only trusted checkpoints and use a trusted population workspace.**
- Resuming trainer and curriculum state does not imply restoring the complete simulator state or bitwise deterministic training.
- Constant/adaptive learning-rate schedules are supported; linear schedules are rejected. Raw checkpoints without PBT metadata cannot reconstruct unsaved entropy, gradient-norm, KL, or mutation-RNG state; see [restore limits](docs/checkpoints.md).
- No reward-weight evolution, PB2 proposals, general resource scheduling, or multi-GPU distributed PPO within a member is claimed.
- Online selection scores are not held-out evaluations. Population members interact and are not independent statistical replications.

## License and attribution

BSD-3-Clause for original contributions, with retained third-party notices. See [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [provenance](docs/provenance.md).

Please use [CITATION.cff](CITATION.cff) when citing the software. Contributions and reproducible bug reports are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
