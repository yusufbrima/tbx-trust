# Multi-site evaluation

| Dataset | TB images | Non-TB images |
| --- | ---: | ---: |
| Shenzhen | 336 | 326 |
| Montgomery | 58 | 80 |
| TBX11K | 800 | 7,462 |

The TBX11K build uses labelled training and validation images. It excludes the unlabelled challenge
test set and the `imgs/extra/` copies of Shenzhen and Montgomery images. The build kept one image
from each of 138 duplicate pairs. The merge checks the pooled images for duplicates across
datasets. All three collections use image identifiers in place of patient IDs.
[TBX11K paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Rethinking_Computer-Aided_Tuberculosis_Diagnosis_CVPR_2020_paper.html) · [Build recipe](../configs/datasets/tbx11k.yaml)

## Prepare the data

```bash
bash scripts/nlm_tb/01_download.sh
bash scripts/multisite/00_download_tbx11k.sh
bash scripts/multisite/01_build.sh
```

The builder writes the pooled dataset to `~/data/tbmxai/tb_multisite` by default. It harmonises
labels to `non_tb` and `tb` and retains `site` for the external split. Set `TBMXAI_MULTISITE` to
use a different dataset location. [Path settings](../scripts/multisite/env.sh)

## Run the baselines

```bash
bash scripts/multisite/02_train.sh
```

| Source | Train/validation | External test sets | DenseNet-121 config |
| --- | --- | --- | --- |
| Shenzhen | 80/20 | Montgomery, TBX11K | [cxr_from_shenzhen.yaml](../configs/multisite/cxr_from_shenzhen.yaml) |
| TBX11K | 85/15 | Shenzhen, Montgomery | [cxr_from_tbx11k.yaml](../configs/multisite/cxr_from_tbx11k.yaml) |

The script runs both directions with seeds 1–3 by default. Set `MULTISITE_SEEDS` to a
space-separated seed list to change this. The paper uses five runs for the main Shenzhen-trained
grid, three for the TBX11K-trained configurations, and ten paired runs for the Shenzhen-to-TBX11K
ConvNeXt-T pretraining contrast. [Transfer configs](../configs/transfer/) · [Experiment scripts](../scripts/experiments/)

In each seed directory, `threshold.json` records the threshold selected on the source validation
split and `tables/subgroups.csv` reports sensitivity and specificity at that threshold for each
test site. `spec_at_sens90` is a separate ROC summary computed on the evaluated split. [Metric definitions](EVALUATION.md)
