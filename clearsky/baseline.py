"""Non-ML baseline from section 1.3, option (2): brighten each band by one constant ratio per chip.

For every chip and band, ratio r_b = median(lit pixels in a ring around the shadow) / median(core shadow pixels).
The output is x * (1 + (r_b - 1) * P), so pixels with P = 0 (including every far-lit pixel) are left unchanged.
This is exactly what "multiply by a constant ratio per band, estimated from bright pixels around the shadow" means;
it assumes the ground under the shadow is the same kind of surface as the ring around it.

    python -m clearsky.baseline --data data --split test
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from . import config as C
from .data import list_split, load_chip
from .metrics import chip_metrics, noise_floor

RING_PX = 10          # width of the lit ring around the shadow, in pixels (100 m)


def ratio_baseline(x, P, valid, ring_px=RING_PX):
    shadow = P > C.EDGE_P
    core = (P >= C.CORE_P) & valid
    ring = binary_dilation(shadow, iterations=ring_px) & ~shadow & valid
    if ring.sum() < 50:                                  # tiny or isolated shadow: use every lit pixel
        ring = ~shadow & valid
    x = x.astype(np.float32)
    if core.sum() == 0 or ring.sum() == 0:
        return x.copy(), np.ones(x.shape[0], np.float32)
    lit = np.median(x[:, ring], axis=1)
    dark = np.maximum(np.median(x[:, core], axis=1), 1e-4)
    r = np.clip(lit / dark, 1.0, 5.0).astype(np.float32)
    return x * (1 + (r[:, None, None] - 1) * P[None].astype(np.float32)), r


def evaluate_baseline(data, split="test"):
    rows = []
    for p in list_split(data, split):
        c = load_chip(p)
        out, r = ratio_baseline(c["x"], c["P"], c["valid"])
        m = chip_metrics(out, c["x"], c["target"], c["P"], c["valid"])
        if m is None:
            continue
        base = chip_metrics(c["x"], c["x"], c["target"], c["P"], c["valid"])
        meta = c["meta"]
        fs, fn = noise_floor(c["x"], c["target"], c["P"], c["valid"])
        rows.append({"file": os.path.basename(p), "region": meta.get("region", "?"),
                     "land_type": C.chip_land_type(meta), **m, "floor_sam": fs, "floor_ndvi": fn,
                     "excess_sam": m["core_sam"] - fs, "excess_ndvi": m["ndvi_mae"] - fn,
                     **{f"input_{k}": base[k] for k in ("core_sam", "ndvi_mae")},
                     **{f"ratio_{b}": float(v) for b, v in zip(C.BANDS, r)}})
    df = pd.DataFrame(rows)
    summary = {"model": "ratio_baseline", "split": split, "chips": len(df),
               **{f"mean_{k}": float(df[k].mean()) for k in ("core_sam", "core_ergas", "core_psnr", "ndvi_mae",
                                                             "input_core_sam", "input_ndvi_mae", "floor_sam",
                                                             "floor_ndvi", "excess_sam", "excess_ndvi")},
               "far_lit_max_change": float(df["far_lit_max_change"].max())}
    return df, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    df, s = evaluate_baseline(a.data, a.split)
    df.to_csv(os.path.join(a.out, f"per_chip_ratio_baseline_{a.split}.csv"), index=False)
    by = df.groupby("land_type")[["core_sam", "ndvi_mae"]].mean().round(4).to_dict("index")
    s["by_land_type"] = by
    with open(os.path.join(a.out, "baseline.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
