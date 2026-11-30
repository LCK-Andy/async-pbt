# Observability: manifest, events, and diagnostics

## Run manifest

The first publication-enabled member writes `manifest.json` at the population
workspace root (`<train_dir>/<workspace>/manifest.json`). Later members keep
that first environment snapshot, so the file describes the population rather
than one member.

Schema version 1 contains:

- `created_at`, `python`, `executable`, `platform`, `hostname`, `cwd`
- `argv` (the first member's launch command)
- `git_commit` (`GITHUB_SHA` or `git rev-parse HEAD`, when available)
- `packages`: `async-pbt`, `torch`, `rl-games`, `numpy`, `PyYAML` (`null` if absent)
- `pbt`: the configured `PbtCfg` fields except the member-local `policy_idx`
- `entrypoint` (the Python entrypoint that started the member)

The manifest is written with a unique temporary file, file fsync, atomic
replace, and a directory fsync. A serialization or I/O failure warns and does
not stop training.

## Event log

Each member appends JSONL records to `<member>/events.jsonl`. One writer owns
the file, so no inter-process lock is needed. Logging is best-effort: a write
or serialization failure warns once and training continues.

Every record contains `schema_version` (currently `1`), `time`, `member`, and
`event`, plus event-specific fields:

| Event | Fields |
|---|---|
| `publication` | `frame`, `iteration`, `score`, `objective_valid`, `checkpoint`, `checkpoint_sha256`, `evaluations`, `evaluation_diagnostics`, `removed` |
| `selection` | `reason`, `donor`, record/donor/comparison counts, `rejections`, `comparisons`, `best_effect`, `best_p_better`, Holm fields |
| `replacement` | `donor`, `lineage`, `donor_lineage`, `recipient_previous_lineage`, `copy_only`, `checkpoint_copy_seconds`, `checkpoint_sha256`, `changed_parameters` |
| `terminal` | `frame`, `epoch`, `checkpoint`, `checkpoint_sha256`, `score` |

Example:

```json
{"event":"selection","frame":4096,"member":0,"reason":"selected","donor":1,"best_effect":0.25,"best_p_better":0.0000003,"schema_version":1,"time":1796031224.5}
```

## Selection diagnostics

For every comparable `(donor, condition)` pair, the selector reports:

- `effect`: success-rate difference, or the configured return/progress difference
- `standard_error` and `threshold`: the values used by the existing decision rule
- `p_better`: one-sided normal approximation of `P(donor > recipient)`
- `p_exceeds_threshold`: one-sided probability that the effect clears the threshold
- `ci95`: normal-approximation 95% interval for the difference
- `p_better_holm`, `holm_significant`: Holm-Bonferroni audit values across the
  comparison set

Selection behaviour is unchanged: the configured threshold still decides, and
the Holm values are audit-only. Repeated publications are not an alpha-spending
scheme, so treat p-values as descriptive rather than confirmatory.

Diagnostics are stored in the publication metadata and mirrored as TensorBoard
scalars:

- `pbt/selection_best_p_better`
- `pbt/selection_best_effect`
- `pbt/selection_holm_significant_pairs`

Comparisons are capped at 50 entries inside metadata; `comparison_count` still
records the full number examined.
