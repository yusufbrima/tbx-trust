# Shenzhen and Montgomery

| Dataset | TB images | Normal images | NLM Open-i archive |
| --- | ---: | ---: | --- |
| Shenzhen | 336 | 326 | `ChinaSet_AllFiles.zip` |
| Montgomery | 58 | 80 | `NLM-MontgomeryCXRSet.zip` |

The image filename supplies the TB label. The accompanying readings supply age and sex. The
builder saves radiologist findings in `readings.csv` for reference and the model configs use
images or demographics as inputs. The collections supply image IDs, so patient-level separation
cannot be verified. [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233/) · [Build recipe](../configs/datasets/nlm_tb.yaml)

## Prepare the data

```bash
bash scripts/nlm_tb/01_download.sh
bash scripts/nlm_tb/02_build.sh
```

The scripts download to `~/data/nlm_tb` and build to `~/data/tbmxai/nlm_tb` by default. Override
these paths with `NLM_TB_RAW` and `TBMXAI_NLM_TB`. The build writes the labels, demographics,
and image manifest and caches resized images. [Path settings](../scripts/nlm_tb/env.sh) · [Dataset format](DATASETS.md)

## Train and test

```bash
bash scripts/nlm_tb/03_train.sh
```

The script runs the three baselines below and compares their predictions on the same test images.
Pass a single config stem, such as `cxr_densenet`, to run one baseline. All three split Shenzhen
80/20 for training and validation and hold out Montgomery for testing.

| Inputs | Model | Config |
| --- | --- | --- |
| Age and sex | Logistic regression | [demographics_lr.yaml](../configs/nlm_tb/demographics_lr.yaml) |
| Chest X-ray | ImageNet-initialised DenseNet-121 | [cxr_densenet.yaml](../configs/nlm_tb/cxr_densenet.yaml) |
| Chest X-ray, age and sex | DenseNet-121 and an MLP with late fusion | [multimodal.yaml](../configs/nlm_tb/multimodal.yaml) |

These NLM baselines select the threshold by Youden's J on Shenzhen validation data. The
multi-site threshold-transfer experiments use a 90% source sensitivity target.
[Multi-site evaluation](MULTISITE.md)

## Tune the image and fusion baselines

```bash
bash scripts/nlm_tb/04_tune.sh
```

The tuning script selects hyperparameters by validation AUROC and reruns the selected configs
with seeds 1–5 by default. It saves the selected configs and comparisons under
`~/tbmxai_runs/nlm_tb_tuned`. [Tuning script](../scripts/nlm_tb/04_tune.sh)
