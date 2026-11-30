# Provenance and license review

## Scope and authority

`async-pbt` is a separate, research-grade RL-Games asynchronous PBT package.
It is not an exact DexPBT reproduction, an official Isaac Lab or RL-Games
release, or evidence of superiority over another training method. Algorithmic
references and lineage are recorded in [references](references.md); this page
records code provenance and licensing.

The extraction was reviewed against `leap-hand/LEAP_Hand_Isaac_Lab` at commit
`c1b4b8151302481525f7718183573f2038fb6915`. Its initial PBT introduction is
`0bbe3b8b203c1bacec68c1f6728dc2dcc6433961`. These identifiers describe source
ancestry; no source repository history is included in this distribution.

The source repository's `README.md` advertised MIT while
`source/LEAP_Isaaclab/setup.py` advertised Apache 2.0. Those inconsistent
repository-wide labels were not treated as permission to relicense third-party
work. For this separate extraction, LCK-Andy explicitly selected BSD-3-Clause
and confirmed authority over the original contributions. Existing Isaac Lab
BSD notices are retained. This decision does not change the source repository's
license or authorize redistribution of its unrelated contents.

## Source-to-package map

In this table, `task/` abbreviates the source directory
`source/LEAP_Isaaclab/LEAP_Isaaclab/tasks/dexsuite_reorient_pbt/` at the pinned
LEAP commit above. Destinations are within this distribution.

| Source | Destination | Extraction treatment |
| --- | --- | --- |
| `task/pbt/pbt_cfg.py` | `src/async_pbt/pbt_cfg.py` | Configuration adapted for a standalone package; conservative Isaac Lab lineage attribution. |
| `task/pbt/mutation.py` | `src/async_pbt/mutation.py` | Adapted upstream mutation helpers with bounded mutation and explicit RNG; Isaac Lab notice retained. |
| `task/pbt/pbt_utils.py` | `src/async_pbt/pbt_utils.py` | Publication, restart staging, RNG and selection utilities; trainer-specific writing split out and robotics parsing moved to adapters. |
| `task/pbt/pbt_utils.py` | `src/async_pbt/integrations/rl_games/checkpoint.py` | RL-Games checkpoint publication boundary split from the utility module. |
| `task/pbt/pbt.py` | `src/async_pbt/integrations/rl_games/pbt.py` | Substantially rewritten LEAP observer; shared Isaac Lab observer-composition lineage acknowledged. |
| `task/pbt/runtime.py` | `src/async_pbt/integrations/rl_games/runtime.py` | CLI and restore helpers; robotics warm-start and policy-prior validators omitted. |
| `task/pbt/best_checkpoint.py` | `src/async_pbt/integrations/rl_games/best_checkpoint.py` | Recipient-local checkpoint ledger and observer integration. |
| `task/pbt/exploration.py` | `src/async_pbt/integrations/rl_games/exploration.py` | Bounded exploration observer; original 2026 Isaac Lab attribution retained. |
| `task/pbt/allegro.py`, `contact.py`, `grasp.py`, `grasp_motion.py` | Corresponding files in `src/async_pbt/adapters/` | Optional completed-episode metric adapters; no simulator task implementation or robot asset is included. |
| `task/evaluation.py` (`comparison_condition` only) and metric parsing in `task/pbt/pbt_utils.py` | `src/async_pbt/adapters/dexsuite.py` | Legacy metric compatibility, not a vendored Dexsuite environment or curriculum. |
| Completed-episode window logic in `task/pbt/pbt_utils.py` | `src/async_pbt/objectives.py` | Generalized objective/episode-window boundary for caller-supplied metrics. |
| `tests/test_dexpbt_pbt.py`, `test_dexpbt_exploration.py`, `test_pbt_rng.py`, `test_pbt_best_checkpoint.py` | Corresponding files in `tests/` | Simulator-free regression tests adapted to the new import/API boundary. |

Package scaffolding, standalone examples, release documentation and new generic
API/test additions are extraction work, not verbatim upstream files. This map
records lineage, not a promise of byte-for-byte identity or behavior parity.
`warm_start.py`, `policy_prior.py`, simulator task definitions, robot assets,
checkpoints, run logs, operational documents and private infrastructure details
are outside the extraction boundary.

## Verified Isaac Lab comparison sources

Primary upstream project: <https://github.com/isaac-sim/IsaacLab>.

The source package's PBT initializer explicitly stated that it was vendored from
`isaaclab_rl/rl_games/pbt`. Git history does **not** record a specific Isaac Lab
vendoring commit. The initial LEAP commit already contains substantial changes:
mutation adds bounds/RNG handling, and the PBT observer/selection/restore code is
largely rewritten. An exact original vendoring revision therefore remains
**unknown**; neither a current installed version nor an equal file is proof of
which commit was used at the time.

For verification, the archived distribution
`isaaclab-3.0.0b2.post1-py3-none-any.whl` was read as a ZIP archive without
executing it or changing an installed environment. Its SHA-256 is:

```text
dd32886588479ffd70f7348019aeac1582eb9ad16c40244f41d9f458f96f73c3
```

The following archived file hashes provide reproducible comparison evidence:

| Archive member | SHA-256 |
| --- | --- |
| `isaaclab_rl/rl_games/pbt/mutation.py` | `b1e8acc591ab4916ff5d1230bb9e758c2589996231b725067b65efc4d1375c57` |
| `isaaclab_rl/rl_games/pbt/pbt.py` | `b7e4c6259950db1da722629a4220a0800d1c1c28bcf79f7a642d923ac8270b4f` |
| `isaaclab_rl/rl_games/pbt/pbt_cfg.py` | `3d62dbef3cc27848aa8629cb9f37a49ce769098caf3a315fa0d1da5858da39e2` |
| `isaaclab_rl/rl_games/pbt/pbt_utils.py` | `f11e537cd87db6d084a3e8dfd684b094545cebcfb939203002c853889210fbf1` |
| `isaaclab_rl/rl_games/pbt/__init__.py` | `13e3966a049c8a6feeee9a8018162ddce6667f9cbdc0d7350644b2176a191def` |
| `isaaclab_rl/rl_games/pbt/__init__.pyi` | `2b52a5b739402bcc0100d1a21eda5937ce1d555b26963f60dc9a52b64bdac070` |

Public GitHub commit `b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8` was independently
pinned as a **comparison reference**, not asserted as the original vendoring
revision. Its
[PBT directory](https://github.com/isaac-sim/IsaacLab/tree/b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8/source/isaaclab_rl/isaaclab_rl/rl_games/pbt)
contains `mutation.py`, `pbt.py`, and `pbt_utils.py` byte-identical to the archive
members above. `pbt_cfg.py` and `__init__.py` differ; `__init__.pyi` was not
available at that public path. The public `pbt_cfg.py` SHA-256 is
`d87ba28f07cffb6eb094aa4f49f444347e17e05d476c4ad822115be8c7799765`.
No single exact upstream tree match is claimed.

The pinned upstream
[LICENSE](https://github.com/isaac-sim/IsaacLab/blob/b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8/LICENSE)
has SHA-256 `df351ebfa8af317bf5a9ad83df63a8b68e4f5c04b71f30767cdb27aa434eac62`.
It is reproduced in `THIRD_PARTY_NOTICES.md`. Its 2022–2025 attribution and the
PBT files' 2022–2026 attribution are both preserved as found.

Direct comparison against the initial LEAP commit confirms shared mutation
helper text and `MultiObserver` callback-composition code. Config/utility code
has much less shared text and was extensively changed; conservative upstream
attribution avoids presenting the whole family as independently authored.
`exploration.py` first appears in that LEAP introduction with its existing
Isaac Lab attribution. No corresponding upstream exploration file/revision was
established, so that notice is preserved without inventing one.

## Relevant LEAP development history

These commits explain why this is a modified extraction rather than a snapshot
of the upstream PBT implementation:

- `0bbe3b8b203c1bacec68c1f6728dc2dcc6433961`: initial local PBT package, bounded
  exploration, completed-episode evaluation and recipient restart work.
- `bf7d42ae0a34ab6eeea297970fe01469a9e3525f`: persistent RNG, Allegro metric
  adapter and checkpoint-best work.
- `104510a25074a2000c973f0fc03b825a663709c7`: contact metric objective and
  terminal-best checkpoint updates.
- `11d724093dbd8f42fb73331942b66bf10a3db2ce`: grasp metric objective.
- `33376d458409e79b91949157b323b5fe7122bbcb`: grasp-motion metric objective;
  its robotics warm-start implementation is not included.
- `18ae69abc8a10d53c6909336219d0acc02090955`: fresh episode-window retention
  and selection eligibility reporting.
- `a1ff1220c27f18cb829fab42649cefcdd99c2948`: policy-prior changes present in
  the source history; that task-specific feature is intentionally omitted.

## License gate and remaining uncertainty

The reviewed extraction lineage is compatible with BSD-3-Clause distribution:
original contributions have explicit release authority and adapted Isaac Lab
PBT code is BSD-3-Clause. No incompatible third-party source was identified in
this reviewed boundary. RL-Games is an external MIT-licensed dependency, not a
vendored trainer; its verified 1.6.5 license is included as a dependency notice.
This finding is bounded to the reviewed source, not legal advice or a license
clearance for future additions or bundled environments.

The original Isaac Lab vendoring revision and the upstream origin, if any, of
the exploration observer remain unestablished. These are disclosed provenance
limits, not claims of an incompatible license. Existing notices must remain.

Before distributing a source archive or wheel, verify that `LICENSE` and
`THIRD_PARTY_NOTICES.md` are included, upstream source headers survive, and no
excluded assets or private files have entered the artifact. Binary
redistributions must reproduce upstream copyright notices, conditions and
disclaimers. Do not imply upstream endorsement. Independently installed or
bundled dependencies retain their own licenses and obligations.
