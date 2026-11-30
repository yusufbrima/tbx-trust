# An Empirical Investigation of Robustness and Generalisation in Chest Radiograph Models for Tuberculosis Screening and Triage Across Multiple Data Sources

Code, configurations and analysis scripts for our work.

The paper separates three properties of TB chest radiograph models at sites they have not seen:
**discrimination** (external AUROC), **decision portability** (whether a threshold fixed on the source
site delivers its intended operating point elsewhere) and **adaptability** (how many confirmed local TB
cases a site needs to reset the threshold).

## Install

```bash
uv sync                                    # exact environment from uv.lock (Python 3.12)
uv run python -c "import torch; print(torch.cuda.is_available())"
uv run pytest --basetemp ~/.cache/tbmxai-pytest
```

The `tbmxai` package (`src/`) is a configuration-driven framework: every model, splitter, metric and
explainer is a registered component named in a YAML config (`docs/CONFIGURATION.md`, `docs/EVALUATION.md`).

## Data (not redistributed)

| Site | Access | Build |
|---|---|---|
| Shenzhen, Montgomery | U.S. National Library of Medicine (public) | `scripts/nlm_tb/01_download.sh`, `02_build.sh` |
| TBX11K | public, CC BY 4.0 | `scripts/multisite/00_download_tbx11k.sh`, `01_build.sh` |
| MIMIC-IV, MIMIC-CXR-JPG | PhysioNet, credentialed access | `scripts/mimic/01*` → `02_select.sh` → `03*` → `04_build.sh` |
| Naija-CXR | Zenodo 10.5281/zenodo.21781842 | `scripts/analysis/naija_site.py build` |

Data locations default to `~/data` and runs to `~/tbmxai_runs` (overridable; see each folder's
`env.sh` and `docs/DATASETS.md`). Naija-CXR images carry burned-in patient identifiers; the code never
displays or exports them. The MIMIC subset used in the paper is fixed by seed and selection settings
(`configs/mimic/build.yaml`, `MIMIC_N_PATIENTS=20000`).

## Repository layout

| Folder | Contents |
|---|---|
| `src/tbmxai/` | the framework (data, models, evaluation, saliency) |
| `configs/` | one YAML per experiment configuration (`nlm_tb/`, `multisite/`, `transfer/`, `pretrain/`, `datasets/`, `mimic/`) |
| `scripts/nlm_tb/`, `scripts/multisite/`, `scripts/mimic/` | download and build each data source; training entry points |
| `scripts/experiments/` | the training runs behind the paper, one script per experiment |
| `scripts/analysis/` | analyses of the trained runs (contrasts, operating points, recalibration, saliency, sites) |
| `scripts/reporting/` | the paper's tables (LaTeX) and figures (PDF) from the analysis outputs |
| `tests/` | unit and integration tests (`uv run pytest`) |

## Experiments

| What | Config(s) | Command |
|---|---|---|
| MIMIC CheXpert pretraining, MIMIC-initialised configurations | `configs/pretrain/`, `configs/transfer/*mimicpt*.yaml` | `scripts/experiments/mimic_pretraining_and_transfer.sh` |
| Shenzhen → Montgomery configurations | `configs/nlm_tb/`, `configs/transfer/nlm_*.yaml` | `uv run tbmxai cv CONFIG --folds 0 --seed 1 ... --seed 5` |
| Shenzhen → TBX11K, TBX11K → Shenzhen | `configs/multisite/`, `configs/transfer/multisite_*.yaml` | as above with seeds 1–3; then seeds 4–5 for Shenzhen → TBX11K (`scripts/experiments/five_seed_grid_and_tbx11k_trained_scoring.sh`) and seeds 4–10 for the two C1 configurations (`c1_extra_seeds.sh`). TBX11K-trained configurations keep three seeds |
| Foundation-model references | `configs/transfer/*xrv*.yaml`, `*raddino*.yaml` | `scripts/experiments/foundation_models.sh` |
| RAD-DINO learning-rate selection | `configs/transfer/raddino_lr/` | `scripts/experiments/raddino_learning_rate.sh`, then `raddino_retuned_scoring.sh` |
| TBX11K-only re-tune (C5) | `configs/multisite/tune_convnext_tbx11k.yaml` | `scripts/experiments/tbx11k_retune.sh` |
| Internal split, shared split | `configs/transfer/internal*/` | `scripts/experiments/internal_split.sh`, `shared_split.sh` |
| Saliency (lung masks, lesion boxes) | — | `scripts/experiments/saliency_lesions.sh`, `saliency_foundation_models.sh` |
| Naija-CXR scoring | — | `scripts/experiments/naija_scoring.sh` |
| TBX11K-trained configurations on Naija-CXR and MIMIC | — | `scripts/experiments/five_seed_grid_and_tbx11k_trained_scoring.sh` |

Each script runs its steps in order and logs `OK` / `FAILED` per step; `scripts/tmux_job.sh NAME CMD...`
runs one in a detached tmux session with a log file. Run one GPU job at a time.

## Analyses → paper

| Paper | Script |
|---|---|
| Pre-specified contrasts and seed-paired (training-variance) analysis | `scripts/analysis/compare_arms.py`, `operating_points.py` |
| External sensitivity, specificity and attainment at fixed thresholds (Section 3.2) | `scripts/analysis/operating_points.py`, `portability_reference.py` → `scripts/reporting/who_targets.py` |
| Detailed operating points, subsets, programme and TBX11K-class tables | `scripts/analysis/operating_points.py` → `scripts/reporting/make_tables.py` |
| TBX11K sensitivity analysis excluding NIH matches | `scripts/analysis/check_nih_overlap.py` → `scripts/analysis/tbx11k_nih_overlap.py` → `scripts/reporting/make_tables.py` |
| No-shift reference, shared-split shift, symptomatic scenario, rank rules | `scripts/analysis/portability_reference.py` → `scripts/reporting/make_tables.py` |
| Figure 2, appendix recalibration figure and model-level attainment table | `scripts/analysis/recalibration.py` → `scripts/reporting/make_figures.py`, `make_tables.py` |
| Recalibration simulation checks | `scripts/analysis/recalibration_checks.py` |
| Active-lesion recalibration against all and sick non-TB controls | `scripts/analysis/recalibration_case_mix.py` → `scripts/reporting/make_tables.py` |
| MIMIC TB site, one film per patient | `scripts/analysis/mimic_tb_site.py`, `mimic_tb_patient.py` (extra `LABEL=RUN_GLOB` arguments add configurations, e.g. the TBX11K-trained ones) |
| Naija-CXR flag rates and per-seed counts (Shenzhen- and TBX11K-trained) | `scripts/analysis/naija_site.py` → `scripts/reporting/make_tables.py` |
| Saliency: lung masks, lesion boxes, overlays | `scripts/analysis/saliency_lungs.py`, `saliency_boxes.py`, `scripts/reporting/saliency_overlays.py` |
| Shared-split sensitivity analysis | `scripts/analysis/score_site.py`, `shared_split.py` |
| Figures | `scripts/reporting/make_figures.py` (writes PDFs into the directory you pass) |

Each analysis script takes its output folder as `OUT_DIR`. The reporting scripts read from
`~/tbmxai_runs/analysis/`: `comparisons/` (`compare_arms.py`), `operating_points/`,
`portability_reference/`, `recalibration/`, `mimic_tb_patient/`, `saliency_boxes/` and the
saliency-lung folders named in `make_figures.py`.

From the saved model predictions, regenerate the fixed-threshold summary and recalibration outputs
with the following commands. The portability reference reads the shared-split summary. The figure
command also reads the saliency analysis outputs.

```bash
analysis_dir="$HOME/tbmxai_runs/analysis"
uv run python scripts/analysis/operating_points.py "$analysis_dir/operating_points"
uv run python scripts/analysis/shared_split.py "$analysis_dir/shared_split"
uv run python scripts/analysis/portability_reference.py "$analysis_dir/portability_reference"
uv run python scripts/analysis/recalibration.py "$analysis_dir/recalibration"
uv run python scripts/analysis/recalibration_case_mix.py "$analysis_dir/recalibration_case_mix"
uv run python scripts/reporting/who_targets.py tables
uv run python scripts/reporting/make_tables.py tables public_recalibration recalibration_case_mix recalibration_rules
uv run python scripts/reporting/make_figures.py figures
```

`figures/recalibration.pdf` is Figure 2. It shows Montgomery and TBX11K alongside a perfect-discrimination
reference. `figures/recalibration_profiles.pdf` shows every model configuration in the appendix.

| WHO benchmark | Minimum sensitivity | Minimum specificity |
|---|---:|---:|
| 2014 triage | 90% | 70% |
| 2025 high-accuracy, one-step screening | 90% | 80% |
| 2025 high-sensitivity test in a two-step approach | 90% | 60% |

The two-step benchmark applies to the high-sensitivity test within the strategy. [WHO 2025 target product profiles](https://www.who.int/publications/i/item/9789240113572)

To reproduce the overlap check, use the built TBX11K dataset and the NIH ChestX-ray14 images in
`~/data/nih_cxr14/images/` with `Data_Entry_2017_v2020.csv` in `~/data/nih_cxr14/raw/`.
The second command applies the existing source-validation thresholds to the full and filtered test
cohorts, for the first three runs of each configuration (as reported in the paper). The CSV output includes counts for all three WHO benchmarks.

```bash
analysis_dir="$HOME/tbmxai_runs/analysis"
uv run python scripts/analysis/check_nih_overlap.py "$HOME/data/nih_cxr14" \
    "$analysis_dir/nih_audit" "$HOME/data/tbmxai/tbx11k"
uv run python scripts/analysis/tbx11k_nih_overlap.py "$analysis_dir/tbx11k_nih_overlap" \
    "$analysis_dir/nih_audit/duplicates.csv"
uv run python scripts/reporting/make_tables.py tables tbx11k_overlap
```

## Notes

- Runs behind the results: five per Shenzhen-trained configuration on Montgomery (11
  configurations, 55 runs) and on TBX11K (8 configurations, 40 runs); three per TBX11K-trained
  configuration. The pre-specified ConvNeXt-T contrasts use the first three seeds, and the
  MIMIC-versus-ImageNet contrast on TBX11K uses ten seed pairs.
- The portability analysis sets each run's threshold at 90% sensitivity on its source validation split
  and applies that threshold unchanged to the external site. The recalibration simulation uses
  locally confirmed TB cases to reset the threshold and estimates attainment for all three benchmarks
  from the same draws. In the recalibration CSVs, `p_who` is the 2014 triage result.

## License

Apache License 2.0 (`LICENSE`). If you use this code, please cite the paper.
