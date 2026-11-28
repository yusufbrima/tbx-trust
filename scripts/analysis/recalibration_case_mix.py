"""Recalibrate on 80 active-lesion TBX11K scores and vary the evaluation negatives.

Usage: python scripts/analysis/recalibration_case_mix.py OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from operating_points import ARMS, R, read, tbx_tb_kind
from recalibration import TBDensity, draw_thresholds, summarise

K, DRAWS = 80, 2000


def simulate(test: pd.DataFrame, kinds: dict[str, str]) -> list[dict]:
    lesion = test["patient_id"].astype(str).str.removeprefix("tbx11k_").map(kinds)
    tb = test["y_true"].eq(1)
    active = test.loc[tb & lesion.eq("active"), "p"].to_numpy(float)
    inactive = test.loc[tb & lesion.eq("obsolete"), "p"].to_numpy(float)
    all_neg = test.loc[~tb, "p"].to_numpy(float)
    sick = test.loc[~tb & test["tbx_class"].eq("sick_non_tb"), "p"].to_numpy(float)
    if (len(active), len(inactive), len(all_neg), len(sick)) != (660, 139, 7462, 3662):
        raise ValueError("TBX11K case-mix counts differ from the fixed-threshold analysis.")

    rng = np.random.default_rng(0)
    density = TBDensity(active)
    scores = np.array([density.sample(K, rng) for _ in range(DRAWS)])
    thresholds, achievable = draw_thresholds(scores, "q05")
    sensitivity = density.sensitivities(thresholds)
    flagged_inactive = 1 - np.searchsorted(np.sort(inactive), thresholds) / len(inactive)
    return [
        {
            "controls": group,
            "n_active": len(active),
            "n_controls": len(neg),
            "n_inactive": len(inactive),
            "inactive_flag_rate": float(flagged_inactive.mean()),
            **summarise(
                sensitivity, np.searchsorted(np.sort(neg), thresholds) / len(neg), achievable
            ),
        }
        for group, neg in (("all", all_neg), ("sick", sick))
    ]


def main() -> None:
    out = Path(sys.argv[1]).expanduser()
    kinds = tbx_tb_kind()
    rows = []
    for arm, sites in ARMS.items():
        if "tbx11k" not in sites:
            continue
        paths = sorted(R.glob(f'{sites["tbx11k"]}/predictions_test.csv'))
        if not paths:
            raise FileNotFoundError(f"No TBX11K predictions for {arm}")
        for path in paths:
            data = read(path.parent, "test")
            for result in simulate(data.loc[data["site"].eq("tbx11k")], kinds):
                rows.append({"arm": arm, "run": path.parent.name, **result})
    per_run = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out / "per_run.csv", index=False)
    g = per_run.groupby(["arm", "controls"], sort=False)
    summary = g.mean(numeric_only=True).assign(runs=g.size()).reset_index()
    summary.to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
