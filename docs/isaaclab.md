# Using the integration with Isaac Lab

Isaac Lab is an optional application of this toolkit, not an installation dependency. The source experiments used the LEAP Hand Isaac Lab project; this release does not copy its robot assets, task definitions, or machine setup.

## Responsibilities of an adapter

An Isaac Lab entrypoint should:

1. Follow its supported simulator startup and task-registration order.
2. Build the environment and native RL-Games configuration.
3. Add the PBT and optional exploration/best-checkpoint observers.
4. Supply complete, newly finished episode summaries in `infos['async_pbt']`.
5. Preserve original launch arguments and apply resume metadata through the runtime integration.
6. Serialize any curriculum state it wants to restore, with explicit compatibility checks.

See the runnable CPU example for trainer wiring and [configuration](configuration.md) for the evidence format. Simulator-specific startup must remain in the application's entrypoint.

## Conditions must describe the evaluated task

Only pool episodes measured under comparable conditions. Include relevant gravity, observation noise, success thresholds, task version, and other settings in the condition identity. A scheduler's nominal curriculum fraction is not a substitute for actual applied physical parameters.

Finish or discard episodes that straddle incompatible conditions according to a documented measurement rule. Never count an inherited donor score or a partial episode as fresh post-replacement evidence.

## Extraction boundaries

| Original responsibility | Standalone responsibility |
|---|---|
| PBT configuration and bounded mutation | Package core |
| Checkpoint publication, restore, re-exec, best-history observation | RL-Games integration |
| Completed-episode aggregation | Generic evidence adapter |
| Dexsuite, Allegro, contact, grasp, and grasp-motion scoring | Application-specific adapter; not bundled as simulator tasks |
| Gravity/noise comparison identity | Application's explicit condition dictionary |
| Curriculum and task-specific policy-prior validation | Application code |
| Stage A-to-B observation padding | Application code; not a generic resume operation |
| Isaac startup and robot assets | Existing robotics project |

The original repository and running experiments have **not** been migrated by this extraction. Old import paths, task IDs, and on-disk checkpoints are not promised drop-in compatibility with this new package. Validate any migration on a copied workspace and retain the original experiment artifacts.

## Validation boundary

The standalone release is validated with CPU tests and a small RL-Games example. Historical simulator execution checks in the source project do not certify a newly wired adapter, every Isaac version, or every physics backend. Perform your own task-specific smoke and checkpoint-resume tests before a population run.
