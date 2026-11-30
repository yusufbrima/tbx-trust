# Experiment configuration

The paper's YAML files specify the dataset, model, split, and evaluation. Start from an existing
config for the experiment you want to run. [Multi-site baselines](../configs/multisite/) · [Transfer experiments](../configs/transfer/) · [MIMIC pretraining](../configs/pretrain/)

## Running a config

Run commands from the repository root after installing the dependencies. This CPU example uses
generated data.

```bash
uv run tbmxai synth /tmp/tbx-trust-example/data
uv run tbmxai run configs/synthetic_tabular.yaml \
    --data-root /tmp/tbx-trust-example/data --output-dir /tmp/tbx-trust-example/run
```

`tbmxai run` runs one config. `tbmxai cv --folds 0` keeps its configured splitter and accepts a
repeatable `--seed` flag. Set `--folds` to 2 or more to use patient-grouped cross-validation instead.
`tbmxai tune` uses validation performance to select parameters from `tuning.search_space`.

## Paths

Configs resolve `${NAME}` against the `paths` mapping and then the environment. Use
`${NAME:-default}` for a fallback. Relative paths resolve from the working directory. The flags
`--data-root`, `--output-root`, and `-p KEY=VALUE` override named `paths` entries. `--output-dir`
sets the destination for the current command directly.

## Fields used in the paper

| Field | Purpose |
| --- | --- |
| `data.dataset`, `data.label_column` | Point to a dataset folder and select the target. `data.use` selects which modality files to load. |
| `view.modalities`, `view.metadata_columns` | Select model inputs and retain metadata such as `site` for splitting and subgroup analysis. |
| `split` | `external` holds out `test_values` of a metadata column. `predefined` uses a supplied assignment such as `dev_split`. |
| `model` | Select the estimator or neural encoders. Set `checkpoint` in an encoder's `params` to load local weights and `freeze: true` to train only the remaining model parameters. |
| `training` | Set the learning rate, batch size, early stopping, and checkpointing for neural models. |
| `evaluation`, `subgroups` | Set metrics, validation threshold selection, bootstrap intervals, and metadata groups. |
| `reporting` | Set report writers, table format, and whether to save predictions. |

The source and test sites are set together. For example, these fields come from the Shenzhen-trained
DenseNet-121 baseline. [Complete config](../configs/multisite/cxr_from_shenzhen.yaml)

```yaml
split:
  name: external
  params:
    column: site
    test_values: [montgomery, tbx11k]
    val_size: 0.2
evaluation:
  threshold_selection: sensitivity
  target_sensitivity: 0.9
```

Set `split.params.split_seed` to keep the split fixed across training seeds, as in the paper's
shared-split sensitivity analysis. Set `training.deterministic: true` to request deterministic
PyTorch operations.

[Dataset format](DATASETS.md) · [Evaluation](EVALUATION.md) · [Output files](OUTPUTS.md) · [Full configuration schema](../src/tbmxai/core/config.py)
