"""Compare Paper A's fixed operating points with the three WHO accuracy references.

Usage: python scripts/reporting/who_targets.py OUT_DIR [--analysis DIR] [--inline MAIN_TEX]

Only aggregate run outputs are read. Each run keeps its source-validation threshold.
The 2025 two-step comparison concerns the high-sensitivity test alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tbmxai.evaluation.threshold import WHO_TB_SPECIFICITY_TARGETS as TARGETS

POPULATIONS = {
    "all": "All",
    "adults": "Adults only",
    "active TB": r"Active vs.\ all",
    "active TB vs. sick negatives": r"Active vs.\ sick",
}
MATRIX_SITES = {
    "montgomery": "Montgomery",
    "tbx11k": "TBX11K",
    "shenzhen": "Shenzhen",
}
ARM_NAMES = {
    "DenseNet-121, ImageNet": "DenseNet, ImageNet",
    "DenseNet-121, MIMIC": "DenseNet, MIMIC",
    "DenseNet-121, MIMIC, frozen": "DenseNet, MIMIC (F)",
    "ConvNeXt-T, ImageNet": "ConvNeXt, ImageNet",
    "ConvNeXt-T, MIMIC": "ConvNeXt, MIMIC",
    "ConvNeXt-T, MIMIC, frozen": "ConvNeXt, MIMIC (F)",
    "TorchXRayVision": "TorchXRayVision",
    "TorchXRayVision, frozen": "TorchXRayVision (F)",
    "RAD-DINO (pre-specified)": r"RAD-DINO ($10^{-4}$)",
    "RAD-DINO, frozen": "RAD-DINO (F)",
    "RAD-DINO (retuned)": r"RAD-DINO ($10^{-5}$)",
}


def summarize(runs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Count attainment at the point estimates and both exact 95% lower bounds."""
    columns = ["sens", "spec", "sens_lo", "spec_lo"]
    if runs[columns].isna().any().any():
        raise ValueError("Every run must supply sensitivity, specificity and both lower bounds.")
    results = runs.copy()
    aggregations = {"runs": ("run", "size")}
    for target, minimum in TARGETS.items():
        for suffix, sensitivity, specificity in (
            ("point", "sens", "spec"),
            ("bounds", "sens_lo", "spec_lo"),
        ):
            col = f"{target}_{suffix}"
            results[col] = (results[sensitivity] >= 0.90) & (results[specificity] >= minimum)
            aggregations[col] = (col, "sum")
    return results.groupby(keys, sort=False, as_index=False).agg(**aggregations)


def read_runs(analysis: Path) -> pd.DataFrame:
    existing = pd.read_csv(analysis / "operating_points/operating_points.csv")
    existing = existing.loc[
        (existing["unit"] == "run") & existing["site"].isin(MATRIX_SITES)
    ].assign(original_test=lambda d: d["site"])
    sick = pd.read_csv(analysis / "portability_reference/sick_negatives.csv").assign(
        site="tbx11k", original_test="tbx11k", population="active TB vs. sick negatives"
    )
    return pd.concat([existing, sick], ignore_index=True)


def latex_table(by_site: pd.DataFrame) -> str:
    rows = []
    abbreviations = {"montgomery": "MC", "shenzhen": "SZ", "tbx11k": "TBX11K"}
    for row in by_site.to_dict("records"):
        counts = [f"{row[f'{target}_point']} / {row[f'{target}_bounds']}" for target in TARGETS]
        source = "SZ" if row["source"] == "Shenzhen" else row["source"]
        transfer = rf"{source} $\to$ {abbreviations[row['site']]}"
        cells = [transfer, POPULATIONS[row["population"]], str(row["runs"]), *counts]
        rows.append(" & ".join(cells) + r" \\")
    return (
        r"""\begin{table}[htbp]
\centering
\caption{Attainment at fixed source-validation thresholds. Each cell gives the number of runs
meeting both numerical targets on the point estimates / on both exact 95\% lower bounds.
The 2025 two-step values apply to the high-sensitivity test alone within that strategy.
SZ = Shenzhen, MC = Montgomery. Active-lesion subsets use all or sick non-TB controls.
Cohort subsets and repeated runs can overlap.}
\label{tab:who-targets}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrrr@{}}
\toprule
Transfer & Population & Runs & 2014 triage & 2025 one-step & 2025 two-step \\
 & & & 90/70 & 90/80 & 90/60 \\
\midrule
"""
        + "\n".join(rows)
        + "\n"
        + r"""\bottomrule
\end{tabular}
\end{table}
"""
    )


def portability_matrix(runs: pd.DataFrame) -> str:
    """Condense the main external cohorts to one row per development cohort and model."""
    all_runs = runs[runs["population"] == "all"]
    keys = ["arm", "site"]
    means = all_runs.groupby(keys, sort=False, as_index=False)[["sens", "spec"]].mean()
    cells = means.merge(summarize(all_runs, keys), on=keys, validate="one_to_one")
    lookup = cells.set_index(keys).to_dict("index")
    reverse = " [TBX11K-trained]"
    groups = {"Shenzhen": [], "TBX11K": []}
    for arm in all_runs["arm"].drop_duplicates():
        name = ARM_NAMES[arm.removesuffix(reverse)]
        row = [name]
        for site in MATRIX_SITES:
            cell = lookup.get((arm, site))
            if cell is None:
                row.append("--")
                continue
            counts = ",".join(str(cell[f"{target}_point"]) for target in TARGETS)
            rates = f"{cell['sens']:.0%}/{cell['spec']:.0%}".replace("%", "")
            row.append(f"{rates} [{counts}]/{cell['runs']}")
        groups["TBX11K" if arm.endswith(reverse) else "Shenzhen"].append(" & ".join(row) + r" \\")

    lines = ["Model & " + " & ".join(MATRIX_SITES.values()) + r" \\", r"\midrule"]
    for source, rows in groups.items():
        lines.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{Developed on {source}}}}} \\")
        lines.extend(rows)
    return (
        r"""\begin{table}[!htbp]
\centering
\caption{External performance at fixed thresholds. Cells show mean sensitivity/specificity (\%),
then counts meeting the three targets on point estimates [2014 triage, 2025 one-step, 2025 two-step]
over the number of runs.
F = frozen encoder. Run ranges, lower-bound attainment and discrimination diagnostics appear in
\appendixref{app:reference}.}
\label{tab:portability-main}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrr@{}}
\toprule
"""
        + "\n".join(lines)
        + "\n"
        + r"""\bottomrule
\end{tabular}
\end{table}
"""
    )


def inline_tables(path: Path, tables: dict[str, str]) -> None:
    original = text = path.read_text()
    for name, table in tables.items():
        begin, end = f"% BEGIN GENERATED {name}\n", f"% END GENERATED {name}"
        before, start, rest = text.partition(begin)
        _, finish, after = rest.partition(end)
        if not start or not finish or begin in after or end in before or end in after:
            raise ValueError(f"{path}: expected one marker pair for {name}")
        text = before + begin + table + end + after
    if text != original:
        path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--analysis", type=Path, default=Path.home() / "tbmxai_runs/analysis")
    parser.add_argument("--inline", type=Path, help="Update the tables in the manuscript")
    args = parser.parse_args()
    runs = read_runs(args.analysis.expanduser())
    reverse = runs["arm"].str.endswith(" [TBX11K-trained]")
    runs["source"] = reverse.map({True: "TBX11K", False: "Shenzhen"})
    by_site = summarize(runs, ["source", "site", "population"])
    by_arm = summarize(runs, ["site", "population", "original_test", "arm"])
    tables = {
        "who_targets": latex_table(by_site),
        "portability_matrix": portability_matrix(runs),
    }
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    by_site.to_csv(out / "by_site.csv", index=False)
    by_arm.to_csv(out / "by_arm.csv", index=False)
    for name, table in tables.items():
        (out / f"{name}.tex").write_text(table)
    if args.inline:
        inline_tables(args.inline, tables)


if __name__ == "__main__":
    main()
