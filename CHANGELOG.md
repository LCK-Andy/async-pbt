# Changelog

## Unreleased

- `cleanup()` now honours retained metadata, protects every referenced
  checkpoint, keeps the newest `keep_back` raw checkpoints, and removes
  unreferenced orphan checkpoints. Added retention and orphan-collection tests.
- Published and staged checkpoints carry SHA-256 and size; restore verifies
  integrity before `torch.load`.
- Atomic YAML/JSON/checkpoint writes now use unique temporary files, file
  fsync, atomic replace, and directory fsync.
- Added a population `manifest.json` and per-member append-only
  `events.jsonl` records for publication, selection, replacement, and terminal
  events.
- Selection diagnostics now report effect size, standard error, one-sided
  p-values, 95% confidence intervals, and Holm-Bonferroni audit fields.
  Selection behaviour is unchanged.
- CI adds a dependency-light core job on Python 3.10–3.13, ruff lint, and a
  coverage floor for the full CPU suite.
- Documentation: observability schema, checkpoint integrity/retention, and
  selection diagnostics.
- Add related-work citations for PBT, Generalized PBT, PB2, DexPBT, LEAP Hand,
  Isaac Lab, and RL-Games, with a `docs/references.md` page and BibTeX.

## 0.1.0

Initial standalone release of the PBT training infrastructure extracted from the LEAP Hand Isaac Lab project.

- Dependency-light core configuration, bounded mutation, and completed-episode evidence handling.
- Optional RL-Games 1.6.5 integration for checkpoint publication, donor inheritance, process replacement, effective parameter restore, and historical best-checkpoint tracking.
- Generic success/return objectives and optional source-project metric adapters.
- CPU continuous-control example and deterministic real-process replacement tests.
- Optional bounded Gaussian exploration observer.
- Packaging, CPU CI, provenance, and BSD-3-Clause licensing with retained upstream notices.

This release does not include robot assets, simulator tasks, pretrained policies, reward-weight evolution, cluster scheduling, or claims of improved learning performance.
