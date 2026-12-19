"""Why is rice (cropland) the hardest group? Test the 'the reference itself changed' hypothesis.

Between the shadowed date and the reference date (up to 15 days) the ground can really change: rice grows, fields
are flooded or drained. Then the reference is not the true answer under the shadow. This can be measured without
the model: on far-lit pixels (no shadow, clear on both dates) the two dates should match; any difference there is
real surface change. If cropland shows more change, and chips with more change get larger model error, the error
is partly in the label, not in the model.

    python -m clearsky.diagnose --data data --per-chip results_per_chip_geo_hybrid_s42_bal-land_type.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config as C
from .data import list_split, load_chip
from .metrics import far_lit_mask, ndvi_mae, sam_deg


def surface_change(data, splits=("train", "val", "test")):
    rows = []
    for split in splits:
        for p in list_split(data, split):
            c = load_chip(p)
            m = far_lit_mask(c["P"]) & c["valid"]
            if m.sum() < 500:
                continue
            meta = c["meta"]
            rows.append({"file": os.path.basename(p), "split": split, "region": meta.get("region", "?"),
                         "land_type": C.chip_land_type(meta),
                         "ref_gap_days": abs(float(meta.get("reference_dt_days", np.nan))),
                         "lit_change_sam": sam_deg(c["x"], c["target"], m),
                         "lit_change_ndvi": ndvi_mae(c["x"], c["target"], m)})
    return pd.DataFrame(rows)


def diagnose(data, per_chip_csv=None):
    ch = surface_change(data)
    out = {"by_land_type": ch.groupby("land_type").agg(chips=("file", "size"), ref_gap_days=("ref_gap_days", "median"),
                                                       lit_change_sam=("lit_change_sam", "median"),
                                                       lit_change_ndvi=("lit_change_ndvi", "median")
                                                       ).round(3).to_dict("index")}
    r, p = spearmanr(ch["ref_gap_days"], ch["lit_change_ndvi"], nan_policy="omit")
    out["gap_vs_lit_change_ndvi"] = {"spearman": float(r), "p": float(p), "n": int(len(ch))}
    if per_chip_csv and os.path.exists(per_chip_csv):
        t = pd.read_csv(per_chip_csv).merge(ch[["file", "ref_gap_days", "lit_change_sam", "lit_change_ndvi"]],
                                            on="file", how="inner")
        for x in ("lit_change_sam", "ref_gap_days"):
            for y in ("core_sam", "ndvi_mae"):
                r, p = spearmanr(t[x], t[y], nan_policy="omit")
                out[f"test_{x}_vs_{y}"] = {"spearman": float(r), "p": float(p), "n": int(len(t))}
    return ch, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--per-chip")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ch, out = diagnose(a.data, a.per_chip)
    ch.to_csv(os.path.join(a.out, "surface_change.csv"), index=False)
    json.dump(out, open(os.path.join(a.out, "diagnosis.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
