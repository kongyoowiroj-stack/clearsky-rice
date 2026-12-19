"""Data-drift check: are new input chips still like the training data?

    python tools/drift_report.py --build-reference --data data              # once, from TRAIN chips only
    python tools/drift_report.py --check restored/batch_summary.csv         # after every batch

Compares the per-chip median reflectance of unshadowed pixels (per band), the shadow share and the share of chips
with Sentinel-1, using the Population Stability Index (PSI). PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 drift:
re-check accuracy on new labelled pairs before trusting the outputs.

Each batch is compared with the most specific reference that has enough training chips: the same REGION, else the
same LAND TYPE (a region never seen in training, e.g. a test region), else all training chips. Round 2 compared a
one-region batch with all regions together and flagged drift on every band; that was a reference problem, not drift."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clearsky import config as C                                                   # noqa: E402
from clearsky.data import far_lit_mask, list_split, load_chip                      # noqa: E402

FEATURES = [f"lit_median_{b}" for b in C.BANDS] + ["shadow_share"]


MIN_REF = 10          # a region / land-type reference needs at least this many training chips
MIN_PSI = 10          # PSI needs at least this many new chips; smaller groups use the out-of-range share instead


def chip_features(c):
    x, P = np.nan_to_num(c["x"]), c["P"]
    lit = far_lit_mask(P)
    meta = c.get("meta", {})
    return {"region": meta.get("region", "?"), "land_type": C.chip_land_type(meta), **{f"lit_median_{b}": float(np.median(x[i][lit])) if lit.any() else np.nan for i, b in enumerate(C.BANDS)},
            "shadow_share": float((P > C.EDGE_P).mean()), "has_sar": bool(c["z"][C.SAR_MASK].any())}


def psi(ref, new, edges):
    r = np.histogram(ref, edges)[0] / max(len(ref), 1)
    n = np.histogram(new, edges)[0] / max(len(new), 1)
    r, n = np.clip(r, 1e-4, None), np.clip(n, 1e-4, None)
    return float(((n - r) * np.log(n / r)).sum())


def _ref_of(df):
    ref = {"values": {k: df[k].dropna().tolist() for k in FEATURES}, "sar_share": float(df["has_sar"].mean()),
           "chips": int(len(df)), "edges": {}}
    for k in FEATURES:
        ref["edges"][k] = np.unique(np.quantile(df[k].dropna(), np.linspace(0, 1, 11))).tolist()
    return ref


def build_reference(data):
    df = pd.DataFrame([chip_features(load_chip(p)) for p in list_split(data, "train")])
    ref = _ref_of(df)
    ref["by_region"] = {r: _ref_of(g) for r, g in df.groupby("region") if len(g) >= MIN_REF}
    ref["by_land_type"] = {t: _ref_of(g) for t, g in df.groupby("land_type") if len(g) >= MIN_REF}
    return ref


def pick_reference(ref, region=None, land_type=None):
    if region in ref.get("by_region", {}):
        return ref["by_region"][region], f"region:{region}"
    if land_type in ref.get("by_land_type", {}):
        return ref["by_land_type"][land_type], f"land_type:{land_type}"
    return ref, "all_train"


def out_of_range(ref_vals, new_vals, lo=2.5, hi=97.5):
    """Share of new chips outside the central 95 % of the reference: robust for a handful of chips, where PSI is
    dominated by empty histogram bins."""
    a, b = np.percentile(ref_vals, [lo, hi])
    return float(((new_vals < a) | (new_vals > b)).mean()) if len(new_vals) else np.nan


def _check_one(ref, new, label):
    rows = []
    for k in FEATURES:
        e = np.array(ref["edges"][k], float)
        if len(e) < 2:
            continue
        vals = new[k].dropna().to_numpy()
        if len(vals) >= MIN_PSI:
            e[0], e[-1] = -np.inf, np.inf
            v = psi(np.array(ref["values"][k]), vals, e)
            rows.append({"reference": label, "feature": k, "test": "PSI", "value": round(v, 3),
                         "status": "stable" if v < 0.1 else "watch" if v < 0.25 else "DRIFT"})
        else:
            v = out_of_range(np.array(ref["values"][k]), vals)
            rows.append({"reference": label, "feature": k, "test": "out_of_range_share", "value": round(v, 3),
                         "status": "stable" if v <= 0.25 else "watch" if v <= 0.5 else "DRIFT"})
    sar_new = float(new["has_sar"].mean()) if "has_sar" in new else np.nan
    rows.append({"reference": label, "feature": "sar_share", "test": "abs_difference", "value": round(abs(sar_new - ref["sar_share"]), 3),
                 "status": "stable" if abs(sar_new - ref["sar_share"]) < (0.2 if len(new) >= MIN_PSI else 0.5) else "DRIFT"})
    return rows


def check(ref, new, by_region=True):
    """by_region=False: the whole batch against all training chips (the round-2 behaviour)."""
    if not by_region or "region" not in new:
        return pd.DataFrame(_check_one(ref, new, "all_train"))
    rows = []
    for region, g in new.groupby("region"):
        lt = g["land_type"].iloc[0] if "land_type" in g else None
        r, label = pick_reference(ref, region, lt)
        rows += [{"batch_region": region, "chips": len(g), **row} for row in _check_one(r, g, label)]
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--reference", default="results/drift_reference.json")
    ap.add_argument("--build-reference", action="store_true")
    ap.add_argument("--check", help="batch_summary.csv from tools/batch_restore.py")
    ap.add_argument("--pooled", action="store_true", help="compare the whole batch with all training chips")
    a = ap.parse_args(argv)
    if a.build_reference:
        os.makedirs(os.path.dirname(a.reference) or ".", exist_ok=True)
        json.dump(build_reference(a.data), open(a.reference, "w"))
        print("reference written:", a.reference)
    if a.check:
        new = pd.read_csv(a.check)
        new = new[new.get("status", "ok") == "ok"] if "status" in new else new
        rep = check(json.load(open(a.reference)), new, by_region=not a.pooled)
        print(rep.to_string(index=False))
        rep.to_csv(os.path.splitext(a.check)[0] + "_drift.csv", index=False)


if __name__ == "__main__":
    main()
