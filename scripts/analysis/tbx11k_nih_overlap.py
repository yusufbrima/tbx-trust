"""Repeat the TBX11K external evaluation after excluding audited NIH matches.

Usage: python scripts/analysis/tbx11k_nih_overlap.py OUT_DIR DUPLICATES_CSV
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from operating_points import ARMS, R, population, rates, read, tbx_tb_kind
from sklearn.metrics import roc_auc_score

from tbmxai.evaluation.threshold import WHO_TB_SPECIFICITY_TARGETS, select_threshold


def duplicate_names(path: Path) -> set[str]:
    audit = pd.read_csv(path)
    matches = audit.loc[audit["site"] == "tbx11k"]
    names = {Path(image).name for image in matches["site_image"]}
    if not names or len(names) != len(matches) or matches["nih_image"].duplicated().any():
        raise ValueError("The overlap audit must contain unique one-to-one TBX11K/NIH matches.")
    return names


def evaluate(excluded: set[str]) -> pd.DataFrame:
    kinds = tbx_tb_kind()
    rows = []
    for arm, sites in ARMS.items():
        if "tbx11k" not in sites:
            continue
        files = sorted(R.glob(f"{sites['tbx11k']}/predictions_test.csv"))
        if not files:
            raise FileNotFoundError(f"Missing TBX11K predictions for {arm}")
        for file in files:
            test, val = read(file.parent, "test"), read(file.parent, "val")
            test = test.loc[test["site"] == "tbx11k"]
            names = test["sample_id"].str.rsplit("|", n=1).str[-1].map(lambda s: Path(s).name)
            matches = names.isin(excluded)
            if set(names[matches]) != excluded or matches.sum() != len(excluded):
                raise ValueError(
                    f"{arm} {file.parent.name}: incomplete or repeated overlap matches"
                )
            if test.loc[matches, "y_true"].ne(0).any():
                raise ValueError("An audited duplicate has a TB-positive label.")
            threshold = select_threshold(
                val["y_true"].to_numpy(),
                val["p"].to_numpy(),
                method="sensitivity",
                target_sensitivity=0.90,
            )
            active = population(test, "tbx11k", "active TB", kinds)
            sick = active.loc[active["y_true"].eq(1) | active["tbx_class"].eq("sick_non_tb")]
            for label, cohort in (
                ("all", test),
                ("active TB", active),
                ("active TB vs. sick", sick),
            ):
                for status, data in (("full", cohort), ("excluded", cohort.loc[~matches])):
                    y, p = data["y_true"].to_numpy(), data["p"].to_numpy()
                    metrics = rates(y, p, threshold)
                    row = {
                        "arm": arm,
                        "run": file.parent.name,
                        "population": label,
                        "cohort": status,
                        "threshold": threshold,
                        "auroc": roc_auc_score(y, p),
                        **metrics,
                    }
                    for key, specificity in WHO_TB_SPECIFICITY_TARGETS.items():
                        row[f"{key}_point"] = metrics["sens"] >= 0.90 and (
                            metrics["spec"] >= specificity
                        )
                        row[f"{key}_bounds"] = metrics["sens_lo"] >= 0.90 and (
                            metrics["spec_lo"] >= specificity
                        )
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    counts = {
        f"{key}_{suffix}": (f"{key}_{suffix}", "sum")
        for key in WHO_TB_SPECIFICITY_TARGETS
        for suffix in ("point", "bounds")
    }
    return rows.groupby(["arm", "population", "cohort"], sort=False, as_index=False).agg(
        runs=("run", "size"),
        n_tb=("n_tb", "first"),
        n_non_tb=("n_non_tb", "first"),
        auroc=("auroc", "mean"),
        sens=("sens", "mean"),
        spec=("spec", "mean"),
        **counts,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("duplicates", type=Path)
    args = parser.parse_args()
    rows = evaluate(duplicate_names(args.duplicates.expanduser()))
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "per_run.csv", index=False)
    summarize(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
