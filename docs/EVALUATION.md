# Evaluation

## External validation

The multi-site experiments train and validate on one source and test on the held-out sites in
`split.params.test_values`. Configs using `threshold_selection: sensitivity` choose the highest
score threshold that reaches `target_sensitivity` on the validation split. The same threshold is
then applied to the external test sets.

| Output | Interpretation |
| --- | --- |
| `auroc` | Ranking performance on the evaluated split. |
| `sensitivity`, `specificity` | Performance at the run's decision threshold. Use these together to assess threshold transfer. |
| `spec_at_sens90` | Best specificity among ROC points with at least 90% sensitivity. This uses labels from the evaluated split to choose the operating point. |

`threshold.json` records a validation-selected threshold. With `subgroups.columns: [site]`,
`tables/subgroups.csv` contains the metrics for each test site that meets `subgroups.min_size`.

The local recalibration simulation uses saved predictions from Montgomery and TBX11K. For each
draw it sets a new threshold from sampled local TB scores and estimates sensitivity and
specificity at that threshold. [Recalibration code](../scripts/analysis/recalibration.py)

## Uncertainty and model comparisons

The evaluation CLI reports percentile bootstrap intervals. The default `bootstrap_unit: patient`
resamples patients with replacement and keeps their observations together. For datasets with image
IDs only, each image forms its own group. These intervals quantify test-sample uncertainty for a
run. Use repeated training seeds to measure variability across training runs.

`tbmxai compare` aligns predictions by sample ID and checks that reference labels agree. It uses the
same bootstrap resample for each model in a pair and applies a Holm correction across pairs within
each metric by default. It also reports DeLong tests for binary AUROC and exact McNemar tests for
accuracy, sensitivity, and specificity. For repeated observations from patients, use the
patient-clustered bootstrap to account for within-patient dependence.

```bash
uv run tbmxai compare path/to/run-a path/to/run-b \
    --name model-a --name model-b --metric auroc --out comparisons/auroc
```

The comparison uses each run's saved threshold when available. The paper's seed-paired analyses
use multiple runs per configuration. [Seed-paired comparisons](../scripts/analysis/compare_arms.py)

## Evaluate saved predictions

`tbmxai evaluate` accepts a CSV containing `y_true` and `prob_<class>` columns. Include `patient_id`
for clustered intervals. To evaluate decision metrics, pass the threshold from the source run
with `--threshold`. The command defaults to 0.5.

```bash
uv run tbmxai evaluate path/to/run/predictions_test.csv -m auroc -m brier
```

For experiments with probability calibration, `evaluation.calibration` fits on validation
predictions before threshold selection. The paper's site recalibration changes the decision
threshold using local TB scores.

## Shared protocols and saliency

For configurations that load different inputs, `tbmxai protocol` writes the common sample set,
patient split, and explanation sample IDs. Set `protocol.path` to that directory in each config.
`tbmxai compare` warns if the runs lack a common protocol fingerprint.

Grad-CAM maps are saved in `explanations/grad_cam.npz`, with sample IDs in the companion index.
The lesion and lung analyses use these maps to measure overlap with annotated regions.
[Saliency scripts](../scripts/experiments/saliency_lesions.sh) · [Explanation outputs](OUTPUTS.md)
