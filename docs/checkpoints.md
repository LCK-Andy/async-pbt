# Checkpoints, replacement, and recovery

## Different kinds of state

A PBT replacement combines **donor training state** with **recipient experiment state**. Treating the donor checkpoint as an ordinary fresh run loses the distinction.

- Donor: policy weights, normalizers, optimizer state, and supported adaptive training state.
- Recipient: population identity, consumed training budget, mutation RNG, and replacement history.
- New branch: mutated supported hyperparameters and newly accumulated episode evidence.

The integration restores effective optimizer/configuration values, not just a displayed YAML configuration. The supported live mutation surface is deliberately limited; an arbitrary configuration key is not automatically safe to mutate. The initial integration supports constant and adaptive learning-rate schedules. Linear scheduling is rejected because inheriting an already-decayed rate without its original schedule base would apply decay twice.

## Publication and selection

Members publish a checkpoint and a metadata companion. Metadata is the publication marker; readers must not infer readiness from a partially written checkpoint alone. Donor selection checks completed-episode evidence, its freshness, and condition compatibility.

A recipient stages the selected donor checkpoint in recipient-owned storage before re-executing its entrypoint. Preserve the original launch arguments and use the supplied runtime helpers for resume metadata and explicit overrides. The CPU example demonstrates the complete wiring.

## Integrity and retention

Every published checkpoint record carries `checkpoint_sha256` and
`checkpoint_size_bytes`. Staging a restart verifies the donor record, hashes the
copy while writing it, and records the copy's digest. Restore verifies the
digest and size before calling `torch.load`, so a truncated or replaced file
fails with a clear error instead of a confusing deserialization failure.

Publication uses a unique temporary file, a file fsync, an atomic replace, and
a directory fsync. YAML metadata and JSON manifests use the same protocol.

`pbt_utils.cleanup` retains:

- the newest `max_yaml` publication records,
- every checkpoint referenced by those retained records,
- the newest `keep_back` checkpoint files as a raw recovery buffer,
- unrelated files such as `final.pth` and `restart/`.

Everything else is removed, including unreferenced orphan checkpoints and
leftover `.tmp` files from a crashed publication. The member directory remains
the unit of ownership; cleanup never reaches outside it.

Checkpoint filenames and companion metadata form a protocol. Do not move individual files, edit member identifiers, or share a member directory between writers while a population is running.

## Evidence after replacement

A donor's score is not a fresh evaluation of the recipient. Partial episodes and previously accumulated windows must not count as post-replacement evidence. Warm-up and post-exploitation adaptation delays are separate from the checkpoint-publication interval.

## Historical best versus PBT donor

The best-checkpoint observer tracks raw reward independently of the configured PBT objective. A historical best policy need not be the current member policy or the preferred PBT donor. Preserve the ledger and referenced immutable checkpoint generations together.

## Recovery limits

- A raw RL-Games checkpoint without a PBT companion can restore the saved optimizer learning rate, but native checkpoints omit some effective settings such as entropy coefficient, gradient norm, and KL threshold. Those remain at launch configuration unless explicitly overridden; the integration warns about this limitation. Preserve companion metadata for full PBT parameter continuity.
- Trainer restore is not a complete simulator-state restore. Environment state is limited to what its adapter explicitly serializes.
- Mutation RNG continuity does not promise bitwise deterministic training.
- Relocating a workspace may invalidate recorded absolute paths. Automatic migration/rebasing is not provided.
- Automatic recovery from an arbitrary machine or process failure is not a scheduling service supplied by this package.
- Respect the original training budget on resume; terminal-budget protection prevents silently beginning another training allocation.

## Filesystem and trust requirements

Use a filesystem that supports the atomic replacement operations used by publication, with one writer per member and a consistent shared namespace. Cloud object stores and arbitrary network-filesystem consistency models have not been certified.

PyTorch checkpoints may use pickle and execute code when loaded. Only consume checkpoints and metadata from trusted participants. This is not a multi-tenant security boundary. Do not expose the population workspace as a public upload directory.
