# TBX-Trust

PyTorch code for training and evaluating chest X-ray models for tuberculosis screening and triage.
The experiments test how thresholds selected at one site perform at another and how recalibration
with local TB cases changes sensitivity and specificity.

## Installation

Use Python 3.12 and `uv`. The training example below uses the CUDA build of PyTorch.

```bash
git clone https://github.com/yusufbrima/tbx-trust.git
cd tbx-trust
uv sync --locked
```

## Datasets

- Shenzhen and Montgomery are available from NLM Open-i. [NLM data setup](docs/NLM_TB.md)
- TBX11K is combined with the NLM datasets for multi-site evaluation. [TBX11K data setup](docs/MULTISITE.md)
- MIMIC-IV and MIMIC-CXR require credentialed PhysioNet access. [MIMIC data setup](docs/MIMIC.md)
- Naija-CXR is available from Zenodo (DOI `10.5281/zenodo.21781842`). [Dataset preparation](scripts/analysis/naija_site.py)

## Training and evaluation

This example trains DenseNet-121 on Shenzhen and tests it on Montgomery and TBX11K. It sets the
decision threshold to reach 90% sensitivity on the Shenzhen validation split and applies that
threshold to both test sets.

```bash
bash scripts/nlm_tb/01_download.sh
bash scripts/multisite/00_download_tbx11k.sh
bash scripts/multisite/01_build.sh
uv run tbmxai cv configs/multisite/cxr_from_shenzhen.yaml --folds 0 --seed 1
```

Runs are saved under `~/tbmxai_runs` by default. See `tables/subgroups.csv` for per-site metrics.
[Output files](docs/OUTPUTS.md)

The YAML files define the models and data splits. The shell scripts run the paper's experiments.
[Model configurations](configs/) · [Experiment scripts](scripts/experiments/)

## Citation

If you use this code, please cite Yusuf Brima, *An Empirical Investigation of Decision-Threshold
Portability and Local Recalibration in Chest Radiograph Models for Tuberculosis Screening and Triage*.

## License

[Apache License 2.0](LICENSE)
