# Dataset format

The NLM, TBX11K, and MIMIC builders write a dataset folder with `dataset.yaml`, a label table, and
one or more input tables. CSV and Parquet are supported. Use `dataset init` to create a template for
a new collection.

```bash
uv run tbmxai dataset init my_dataset --modality images
```

## Tables

| File | Contents in addition to the join keys |
| --- | --- |
| `labels.csv` | Declared targets and metadata for splits or subgroups, such as `site`. Required. |
| `images.csv` | `image_path` and optional image metadata. Paths can be absolute or relative to `image_root`, which defaults to the dataset folder. |
| `tabular.csv` | Model input features. `feature_time`, if present, is reserved for checking when inputs were recorded. |
| `reports.csv` | `report_text`. |

Use `patient_id` in every table. Add `study_id` to study-level tables when patients have multiple
studies. Tables with `study_id` on both sides join on both keys. A patient-level table can supply
the same demographics to every study for that patient. Use stable patient identifiers across all
tables, including when a patient has multiple images. The validator checks for joins that would
multiply rows.

For collections that supply image identifiers only, set `patient_ids: assumed`. Splitting then
groups by the supplied identifiers, which cannot guarantee separation of patients.

## Manifest

`dataset.yaml` declares the targets, class order, and optional image root. For a binary target,
put the positive class last. Set `time_column` to a column in the label table when the dataset
records prediction times.

```yaml
format_version: '2.0'
name: my_dataset
patient_ids: provided
image_root: /data/radiographs
labels:
  tb:
    classes: [non_tb, tb]
```

## Build and validate

`dataset index-images` creates an image manifest from a directory. Run it before filling the label
table if your collection only provides images. The CLI lists the supported ways to extract IDs.

```bash
uv run tbmxai dataset index-images --help
uv run tbmxai dataset validate my_dataset --check-images 0
```

`--check-images 0` checks all images. Validation checks paths, keys, label values, and, when
timestamps are present, features recorded after the prediction time. It also flags potential image
duplicates. For report-derived targets, keep the report text out of the model inputs.

The standard builders use `dataset build` with a recipe. The multi-site builder uses `dataset merge`
to pool the datasets and harmonise the label values. [Recipes](../configs/datasets/) · [Multi-site preparation](MULTISITE.md)

## Use in a config

```yaml
data:
  dataset: /data/my_dataset
  label_column: tb
  use: [images]
view:
  modalities: [imaging]
  metadata_columns: [site]
```

`data.use` controls the tables loaded and can change the sample unit. `view.modalities` controls
the model inputs after loading. For comparisons on the same imaging cohort, retain the image
table even when fitting a tabular baseline.
