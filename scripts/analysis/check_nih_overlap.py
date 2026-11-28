"""Near-duplicate check of NIH ChestX-ray14 against the evaluation sites (pretraining leakage).

Every image is reduced to a 256-bit difference hash (dHash, 17x16 grayscale) and a 64x64
thumbnail. Pairs of an NIH image and an evaluation-site image whose hashes differ in at most
--max-bits bits are candidates; a candidate is a duplicate when the Pearson correlation of the two
thumbnails is at least --min-corr. Every image of an NIH patient with a duplicate is written to
exclude_images.csv, which the NIH pretraining configs pass as data.exclude_images; the pairs are in
duplicates.csv.

Defaults from a positive control (TBX11K extra/mc+shenzhen: 400 re-encoded, resized copies of NLM
images): every copy was within 4 bits of its original with correlation 1.00, while the nearest
unrelated image was at least 13 bits away with correlation at most 0.97. The check finds re-encoded
or resized copies; cropped or contrast-changed copies may be missed.

Sites: the standard datasets of NLM TB (Shenzhen and Montgomery) and TBX11K. Only aggregate counts
are printed.

Usage: python scripts/analysis/check_nih_overlap.py NIH_ROOT OUT_DIR SITE_DATASET [SITE_DATASET ...]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image


def signature(path: str) -> tuple[np.ndarray, np.ndarray]:
    """dHash (256 bits, as four uint64) and a 64x64 uint8 thumbnail of one image."""
    with Image.open(path) as img:
        g = img.convert("L")
        small = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
        thumb = np.asarray(g.resize((64, 64), Image.BILINEAR), dtype=np.uint8)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).view(">u8").astype(np.uint64), thumb


def signatures(paths: list[str], workers: int) -> tuple[np.ndarray, np.ndarray]:
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(signature, paths, chunksize=256))
    return np.stack([h for h, _ in out]), np.stack([t for _, t in out])


def cached(name: str, paths: list[str], out: Path, workers: int) -> tuple[np.ndarray, np.ndarray]:
    f = out / f"signatures_{name}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if list(z["paths"]) == paths:
            return z["hash"], z["thumb"]
    h, t = signatures(paths, workers)
    np.savez(f, paths=np.array(paths), hash=h, thumb=t)
    return h, t


def site_images(dataset: Path) -> pd.DataFrame:
    spec = yaml.safe_load((dataset / "dataset.yaml").read_text())
    root = Path(spec["image_root"]).expanduser()
    images = pd.read_csv(dataset / "images.csv")
    return pd.DataFrame(
        {
            "site": dataset.name,
            "patient_id": images["patient_id"].astype(str),
            "image_path": [str(root / p) for p in images["image_path"]],
        }
    )


def corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of two stacks of thumbnails."""
    a = a.reshape(len(a), -1).astype(np.float32)
    b = b.reshape(len(b), -1).astype(np.float32)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(1) / np.maximum(den, 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("nih_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("sites", type=Path, nargs="+")
    ap.add_argument("--max-bits", type=int, default=12)
    ap.add_argument("--min-corr", type=float, default=0.99)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    nih_root = args.nih_root.expanduser()
    labels = pd.read_csv(nih_root / "raw" / "Data_Entry_2017_v2020.csv")
    nih_paths = [str(nih_root / "images" / n) for n in labels["Image Index"]]
    sites = pd.concat([site_images(s.expanduser()) for s in args.sites], ignore_index=True)
    print(f"NIH images {len(nih_paths)}; site images {sites.groupby('site').size().to_dict()}")

    nh, nt = cached("nih", nih_paths, out, args.workers)
    sh, st = cached("sites", sites["image_path"].tolist(), out, args.workers)

    rows = []
    step = 32  # 32 x 112k x 4 uint64 per block
    for start in range(0, len(sh), step):
        block = sh[start : start + step]
        dist = np.bitwise_count(block[:, None, :] ^ nh[None, :, :]).sum(-1, dtype=np.uint16)
        si, ni = np.nonzero(dist <= args.max_bits)
        if len(si):
            si = si + start
            c = corr(st[si], nt[ni])
            rows.append(pd.DataFrame({"site_index": si, "nih_index": ni,
                                      "bits": dist[si - start, ni], "corr": c}))  # fmt: skip
    cand = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["site_index", "nih_index", "bits", "corr"])
    )
    cand["site"] = sites["site"].to_numpy()[cand["site_index"].astype(int)]
    cand["site_image"] = sites["image_path"].to_numpy()[cand["site_index"].astype(int)]
    cand["nih_image"] = np.array(nih_paths)[cand["nih_index"].astype(int)]
    cand = cand.sort_values(["corr"], ascending=False)
    cand.drop(columns=["site_index", "nih_index"]).to_csv(out / "candidates.csv", index=False)

    dup = cand[cand["corr"] >= args.min_corr]
    dup.drop(columns=["site_index", "nih_index"]).to_csv(out / "duplicates.csv", index=False)
    # Leave out every image of an NIH patient with a duplicate: follow-up films of the same person
    # would still let pretraining see a patient of the evaluation site.
    patient_of = dict(zip(nih_paths, labels["Patient ID"].astype(int), strict=True))
    patients = {patient_of[p] for p in dup["nih_image"]}
    excluded = [p for p in nih_paths if patient_of[p] in patients]
    pd.DataFrame({"image_path": excluded}).to_csv(out / "exclude_images.csv", index=False)
    summary = {
        "nih_images": len(nih_paths),
        "site_images": sites.groupby("site").size().to_dict(),
        "max_bits": args.max_bits,
        "min_corr": args.min_corr,
        "candidate_pairs": len(cand),
        "candidate_pairs_by_site": cand.groupby("site").size().to_dict(),
        "corr_quantiles": cand["corr"].quantile([0.5, 0.9, 0.99, 1.0]).round(3).to_dict()
        if len(cand)
        else {},
        "duplicate_pairs": len(dup),
        "duplicate_pairs_by_site": dup.groupby("site").size().to_dict(),
        "duplicate_site_images_by_class": dup["site_image"]
        .str.extract(r"imgs/([a-z]+)/")[0]
        .value_counts()
        .to_dict(),
        "nih_images_duplicated": int(dup["nih_image"].nunique()),
        "nih_patients_excluded": len(patients),
        "nih_images_excluded": len(excluded),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
