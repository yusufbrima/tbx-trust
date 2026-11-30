#!/usr/bin/env bash
# 1) Seeds 4-5 for the six Shenzhen -> TBX11K configurations that had three runs, so every
#    configuration in that grid has five runs (the two C1 configurations already have ten:
#    c1_extra_seeds.sh). Seeds append to each run directory with the resolved seed-1 config.
# 2) Score the three TBX11K-trained configurations on Naija-CXR and on MIMIC (site level and
#    one film per patient). Inference only; writes new analysis folders.
# One GPU job at a time. Checkpoints deleted after each configuration.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
R="$HOME/tbmxai_runs"
A="$R/analysis"
step() { local name="$1"; shift; echo "=== $(date -u +%H:%M) START $name"; if "$@"; then echo "=== $(date -u +%H:%M) OK $name"; else echo "=== $(date -u +%H:%M) FAILED $name"; fi; }

add_seeds() {
  local d="$R/$1"
  if [ -d "$d/seed4" ] && [ -d "$d/seed5" ]; then echo "  $1 already has seeds 4 and 5"; return 0; fi
  cp "$d/seed1/config.yaml" "$d/config_seed1_resolved.yaml"
  uv run tbmxai cv "$d/config_seed1_resolved.yaml" --folds 0 --seed 4 --seed 5 --output-dir "$d" || return 1
  rm -rf -- "$d"/seed4/checkpoints "$d"/seed5/checkpoints
}
for cfg in \
  multisite/cxr_from_shenzhen \
  transfer/multisite_xrv_from_shenzhen \
  transfer/multisite_xrv_frozen_from_shenzhen \
  transfer/multisite_raddino_from_shenzhen \
  transfer/multisite_raddino_frozen_from_shenzhen \
  transfer/raddino_lr/multisite_h0.000755_e1e-05 ; do
  step "seeds 4-5 $cfg" add_seeds "$cfg"
done

TBX=(
  "DenseNet-121, ImageNet [TBX11K-trained]=$R/multisite/cxr_from_tbx11k/seed*"
  "ConvNeXt-T, ImageNet [TBX11K-trained]=$R/multisite_retuned/imagenet/seed*"
  "ConvNeXt-T, MIMIC [TBX11K-trained]=$R/multisite_retuned/mimic/seed*"
)
TBX_REL=(
  "DenseNet-121, ImageNet [TBX11K-trained]=multisite/cxr_from_tbx11k/seed*"
  "ConvNeXt-T, ImageNet [TBX11K-trained]=multisite_retuned/imagenet/seed*"
  "ConvNeXt-T, MIMIC [TBX11K-trained]=multisite_retuned/mimic/seed*"
)
step "Naija-CXR, TBX11K-trained" \
  uv run python scripts/analysis/naija_site.py score "$A/naija_site_tbx11k_trained" "${TBX[@]}"
step "MIMIC site, TBX11K-trained" \
  uv run python scripts/analysis/mimic_tb_site.py score "$A/mimic_tb_site_tbx11k_trained" "${TBX[@]}"
# mimic_tb_patient.py reads per-film scores from mimic_tb_site_v2/predictions; copying the new
# files there leaves that folder's summary untouched.
cp "$A/mimic_tb_site_tbx11k_trained/predictions/"*.csv "$A/mimic_tb_site_v2/predictions/"
step "MIMIC patients, all configurations" \
  uv run python scripts/analysis/mimic_tb_patient.py "$A/mimic_tb_patient_full" "${TBX_REL[@]}"
echo "=== $(date -u +%H:%M) five_seed_grid_and_tbx11k_trained_scoring done"
