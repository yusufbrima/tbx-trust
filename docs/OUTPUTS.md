# Run outputs

By default, a single run writes to `~/tbmxai_runs/<name>/<timestamp>/` for the paper's configs.
Use `--output-dir` to choose a run directory. Files depend on the configured writers and whether
the run uses threshold selection, calibration, or explanations.

| File | Contents |
| --- | --- |
| `config.yaml` | Resolved YAML for rerunning the experiment. |
| `run_info.json` | Git revision, working tree status, seed, package versions, and hashes of the config and input tables. |
| `splits.csv` | Sample and patient IDs with their split assignments. |
| `predictions_val.csv`, `predictions_test.csv` | Labels, class probabilities, sample and patient IDs, and available metadata. |
| `threshold.json`, `calibration.json` | Validation-selected decision threshold or fitted probability calibration parameters, when enabled. |
| `metrics.json`, `tables/metrics.csv` | Metrics and intervals by split. `tables/subgroups.csv` contains configured subgroup metrics. |
| `report.html`, `report.md` | Human-readable run summaries. |
| `model.pkl`, `checkpoints/`, `history.csv` | Saved model and, for neural runs with these outputs enabled, training checkpoints and epoch history. |
| `xai_samples.csv`, `explanations/` | Explanation sample IDs and saved attribution arrays or tables. |

The tables can be saved as CSV, Parquet, or both via `reporting.table_format`. Per-site results
for the multi-site configs appear in the `site` rows of the subgroup table.

## Repeated runs

`tbmxai cv` writes one run directory per seed and fold, such as `seed1` or `seed1_fold0`.
`cv_runs.csv` holds the metrics for individual runs. `cv_summary.csv` gives the mean, standard
deviation, and range across runs. With K-fold cross-validation, `oof_predictions_seed1.csv` and
`oof_metrics.csv` hold pooled test-fold predictions and their metrics.

## Load or rerun a result

Use a run created by the synthetic example or substitute your own path.
[Synthetic example](CONFIGURATION.md#running-a-config)

```python
import tbmxai

run = tbmxai.load_run("/tmp/tbx-trust-example/run")
test_predictions = run["predictions"]["test"]
test_metrics = run["tables"]["metrics"].query("split == 'test'")
```

```bash
uv run tbmxai run /tmp/tbx-trust-example/run/config.yaml \
    --output-dir /tmp/tbx-trust-example/rerun
```

Use the original dataset version and pretrained weights when rerunning. `run_info.json` identifies
the environment and input tables, and `splits.csv` records the assignments used for evaluation.
