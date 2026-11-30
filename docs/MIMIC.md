# MIMIC data preparation

The study uses a 20,000-patient selection for supervised chest X-ray pretraining and an
external TB evaluation. The download scripts use these credentialed PhysioNet releases.

- [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/)
- [MIMIC-IV-ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/)
- [MIMIC-CXR-JPG 2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)
- [MIMIC-CXR 2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/)

## Paths and downloads

Run these commands from the repository root. The shell scripts read the following environment
variables. [Shell settings](../scripts/mimic/env.sh) · [Selection config](../configs/mimic/build.yaml)

| Variable | Default |
| --- | --- |
| `PHYSIONET_USER` | Set this to your PhysioNet username. |
| `MIMIC_DIR` | `~/data/physionet` |
| `TBMXAI_MIMIC_OUT` | `~/data/tbmxai/mimic_subset` |
| `MIMIC_N_PATIENTS` | `20000` when using the shell workflow. |
| `MIMIC_MAX_SIDE` | `1024` pixels for the longest side of each downloaded image. Set it to an empty string to preserve image size. |
| `TBMXAI_OUTPUT_ROOT` | `~/tbmxai_runs` |

```bash
export PHYSIONET_USER=your_physionet_username
bash scripts/mimic/01_download_tables.sh
bash scripts/mimic/02_select.sh
bash scripts/mimic/03_download_images.sh
```

Run `bash scripts/mimic/status.sh` to check download progress. With access to the PhysioNet
Google Cloud mirror, `03b_download_images_gcs.sh` can replace the image download step. Set
`GCP_BILLING_PROJECT` to the project used for requester-pays requests. [GCS download script](../scripts/mimic/03b_download_images_gcs.sh)

To check selection and dataset assembly on generated data, run `bash scripts/mimic/00_dry_run.sh`.
It requires no PhysioNet account.

## Selection and patient split

Selection uses frontal images linked to a hospital admission or emergency department stay. It
includes patients positive for `tb_episode`, `tb`, or `hiv_pneumonia` first, then selects the
remaining patients at random with seed 42. `selection/image_urls.txt` lists the selected images.
`selection/selection_info.json` records cohort counts and prevalence before and after enrichment.

`selection/dev_split.csv` assigns patients to training, validation, and test in 70/10/20 proportions.
For the standard dataset tables, run `bash scripts/mimic/04_build.sh`. The builder copies the split
into `labels.parquet` as `dev_split` and writes image manifests, available reports, EHR features,
and `build_info.json`. [Table format](DATASETS.md)

## Pretraining

```bash
bash scripts/mimic/06_pretrain.sh
```

This trains DenseNet-121 and ConvNeXt-T on 14 CheXpert findings using the selection and downloaded
images. Pretraining fits on `train`, selects weights using `val`, and excludes `test` patients and
patients with a TB episode. Each backbone writes `backbone.pt` under
`$TBMXAI_OUTPUT_ROOT/pretrain/`. Transfer configs load this file as the encoder checkpoint.
[Pretraining configs](../configs/pretrain/) · [Transfer config example](../configs/transfer/nlm_convnext_mimicpt.yaml)

## External TB evaluation

With the default data paths, build the external image cohort with the following command.

```bash
uv run python scripts/analysis/mimic_tb_site.py build
```

The cohort uses TB-episode-positive studies and TB-episode-negative studies from held-out test
patients as controls. The scoring script accepts saved runs, and the patient-level analysis
uses one film per patient. TorchXRayVision and RAD-DINO used MIMIC-CXR in their original training,
so their scores can reflect prior exposure to this cohort.
[Image-level scoring](../scripts/analysis/mimic_tb_site.py) · [Patient-level evaluation](../scripts/analysis/mimic_tb_patient.py)
