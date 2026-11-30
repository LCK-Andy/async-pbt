# Configuration and completed-episode evidence

## Population configuration

`PbtCfg` validates the population settings. The RL-Games integration receives a dictionary with two top-level entries: `params` contains native RL-Games parameters and `pbt` contains PBT settings. See the CPU example for a complete executable configuration.

Important fields:

| Field | Meaning |
|---|---|
| `enabled` | Enable population publication and PBT behavior |
| `selection_enabled` | Allow exploitation; disable for independent-training controls |
| `policy_idx`, `num_policies` | Unique member identity and population size |
| `directory` | Optional shared base directory; defaults to the trainer's `train_dir` |
| `workspace` | Population subdirectory beneath that shared base |
| `interval_steps` | Publication/comparison cadence in environment transitions, not seconds |
| `min_completed_episodes` | Minimum complete evidence before eligibility |
| `warmup_steps` | Initial training period before exploitation |
| `adaptation_steps` | Recipient adaptation period after exploitation |
| `max_score_age_seconds` | Maximum wall-clock age of published evidence |
| `max_frame_lag` | Allowed progress lag for peer evidence |
| `mutation_rate`, `change_range` | Mutation probability and multiplicative factor range |
| `mutation_bounds` | Explicit lower/upper bounds for every mutable parameter |
| `initial_diversity` | Perturb initial member configurations within bounds |
| `copy_only` | Inherit without parameter mutation for controlled experiments |

Cadence is not a promise of replacement. A member can publish repeatedly without finding an eligible superior donor.

Supported live RL-Games mutation keys use the source configuration namespace:

```python
{
    'agent.params.config.learning_rate': 'mutate_float',
    'agent.params.config.grad_norm': 'mutate_float',
    'agent.params.config.kl_threshold': 'mutate_float',
    'agent.params.config.entropy_coef': 'mutate_float',
}
```

Specify bounds for every included key. Available mutation functions do not imply that arbitrary RL-Games parameters can be changed during a running experiment.

## Generic environment evidence

Supply only newly completed episodes in the step information dictionary:

```python
infos['async_pbt'] = {
    'schema_version': 1,
    'protocol': 'completed_episodes_v1',
    'groups': [{
        'condition': {'task': 'my-task-v1', 'difficulty': 0},
        'completed_episodes': 4,
        'success_count': 2,
        'return_sum': 12.5,
    }],
}
```

`return_sum` is the sum of raw returns across those completed episodes, not the average or a step reward. `success_count` counts successful episodes according to a fixed task definition. Conditions must be JSON-compatible and identify comparable measurements. Do not mix different conditions into a single group.

Do not repeatedly submit the same episode, emit unfinished episodes, or include evidence accumulated before restoring a different policy. Conditions and success definitions must be documented by the application.

## Objectives

- `success_return` is the generic default. It prioritizes success evidence; the zero-success comparison uses mean completed return.
- `return` explicitly selects using mean completed raw return.
- Optional metric adapters retain source-project objective definitions for Dexsuite, Allegro, contact, grasp, and grasp-motion experiments. They do not install those simulator tasks or certify a new simulator integration.

For a different metric, supply an appropriate window/selector adapter to `PbtAlgoObserver` rather than relabeling unrelated measurements as successes. Keep online selection and held-out evaluation distinct.

## Initialization and resume

Native parameters are configured first. Resume companion parameters are then applied, followed by explicit command-line overrides. Initial diversity is for a fresh population, not a second randomization of resumed members. Use the integration's runtime helpers and preserve the original argument list so re-exec retains the task, device, population identity, and other launch choices.

## Selection diagnostics and observability

Each selection decision also reports effect sizes and uncertainty for every
comparable donor/condition pair: `effect`, `standard_error`, `threshold`,
`p_better`, `p_exceeds_threshold`, `ci95`, and Holm-Bonferroni audit fields.
The threshold rule still decides; the new fields are for audit and analysis.
See [observability](observability.md) for the full schema.

The first member writes a population `manifest.json`. Each member appends
`events.jsonl` with publication, selection, replacement, and terminal events.
Both are best-effort: a write failure warns and training continues.
