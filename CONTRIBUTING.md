# Contributing

`async-pbt` is research-grade RL-Games asynchronous population-based training,
not an exact DexPBT reproduction or a claim of superiority over other methods.
Changes should preserve that scope and distinguish execution checks from
learning-quality evidence.

## Before proposing a change

1. Open an issue describing the behavior or integration need and the smallest
   reproducible case. Do not include private logs, remote machine addresses,
   credentials, datasets, or checkpoint files.
2. Keep the simulator-free core independent of RL-Games, torch, and robotics
   packages. Trainer-specific lifecycle behavior belongs in the integration.
3. Add or update tests for the behavior you change, especially interrupted
   publication, stale/incomparable scores, recipient-owned accounting/RNG,
   restart argument identity, and best-checkpoint preservation.
4. Run the test commands in `README.md`. State which optional integration tests
   ran, which dependencies/versions were used, and which checks were skipped.
   Do not report skipped or mocked integration tests as real training evidence.

## Licensing and provenance

Submit only material you have the right to contribute under BSD-3-Clause.
Contributions are accepted under the project's existing license; copyright
ownership is not transferred by contribution. Keep existing copyright and SPDX
notices. For adapted third-party material, include its exact origin, a pinned
revision when known, applicable license, and a description of modifications.
If the revision is unknown, say so rather than inventing one. Update
`THIRD_PARTY_NOTICES.md` and `docs/provenance.md` as appropriate.

Do not copy simulator implementations, robot assets, datasets, vendor binaries,
operational runbooks, credentials, or repository history into this package.
Do not change license identifiers based only on a dependency's package metadata.

## Pull requests

Explain the problem, the intended behavior, test results, compatibility impact,
and any change to on-disk checkpoint or publication formats. Keep unrelated
refactors separate. Changes to selection objectives or exploration bounds need
an explicit rationale; a successful smoke test is not evidence of improved
learning or safety. Benchmark claims require comparable conditions, seeds,
budgets, baselines, and reproducible measurements.

Checkpoint deserialization can execute code, and restart arguments can launch
processes. Test with your own trusted artifacts and private local workspaces.
Do not attach untrusted checkpoints to issues or ask others to load them.
