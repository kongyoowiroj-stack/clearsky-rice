"""Evaluation on a course split (default `test`) and model comparison (sections 3.1, 3.3).

    python -m clearsky.evaluate --data data --ckpt runs/geo_hybrid_s42/best.pt --split test
    python -m clearsky.evaluate --compare            # table of all MLflow runs + the selection rule
"""
import argparse
import json
import os

import mlflow
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import models as M
from .confidence import calibrate, confidence_map, pixel_sam_deg, shares
from .data import list_split, load_chip, make_input
from .metrics import chip_metrics, noise_floor


def evaluate(ckpt, data, split="test", device="cpu", drop_sar=False, limit=0):
    model, ck = M.load(ckpt, device)
    scale = ck["scale"]
    rows, calib = [], []
    paths = list_split(data, split)
    for p in paths[:limit or None]:
        c = load_chip(p)
        inp = make_input(c, scale, use_sar=True, drop_sar=drop_sar)
        res = M.predict(model, inp, c["x"], device)
        out, P, v = res["out"], c["P"], c["valid"]
        m = chip_metrics(out, c["x"], c["target"], P, v)
        if m is None:
            continue
        base = chip_metrics(c["x"], c["x"], c["target"], P, v)            # no correction at all
        floor_sam, floor_ndvi = noise_floor(c["x"], c["target"], P, v)    # error a perfect restoration would show
        conf = confidence_map(P, res["aux"] if ck["name"] in M.PHYSICS else np.ones_like(c["x"]), inp[M.N_IN:]
                              if inp.shape[0] > M.N_IN else np.zeros((C.N_SAR,) + P.shape, np.float32),
                              x=c["x"], cloud_dist=c["aux"][2] if "aux" in c else None)
        err = pixel_sam_deg(out, c["target"])
        err[~v] = np.nan
        calib.append((conf, err))
        meta = c["meta"]
        rows.append({"file": os.path.basename(p), "region": meta.get("region", "?"),
                     "land_type": C.chip_land_type(meta), "scene": meta.get("scene", "?"),
                     "has_sar": bool(meta.get("has_sar", False)), "dt_days": meta.get("dt_days", np.nan),
                     **m, **{f"input_{k}": base[k] for k in ("core_sam", "ndvi_mae", "core_ergas")},
                     "floor_sam": floor_sam, "floor_ndvi": floor_ndvi,
                     "excess_sam": m["core_sam"] - floor_sam, "excess_ndvi": m["ndvi_mae"] - floor_ndvi,
                     **{f"conf_{k}": s for k, s in shares(conf).items()}})
    df = pd.DataFrame(rows)
    level_err, ordered = calibrate(calib)
    summary = {"model": ck["name"], "version": ck.get("version", ""), "split": split, "chips": len(df),
               "drop_sar": drop_sar,
               **{f"mean_{k}": float(df[k].mean()) for k in ("core_sam", "core_ergas", "core_psnr", "ndvi_mae",
                                                             "edge_sam", "input_core_sam", "input_ndvi_mae",
                                                             "floor_sam", "floor_ndvi", "excess_sam", "excess_ndvi")},
               "far_lit_max_change": float(df["far_lit_max_change"].max()),
               "confidence_mean_error_deg": level_err, "confidence_ordering_ok": ordered}
    return df, summary


def compare_configs(tracking_uri="sqlite:///mlflow.db", experiment="clearsky-rice-r2", metric="best_val_core_sam_macro",
                    tol=0.05):
    """Round-2 selection rule (written down on 16 Nov 2026, before any round-2 run was trained):
    every configuration is trained with several seeds; its score is the MEAN over seeds of the validation core SAM
    averaged over land types (each land type counts equally, so rice is not outweighed by forest). Only
    configurations whose far-lit change is 0 for every seed are eligible. Among configurations within `tol` degrees of
    the best, prefer fewer parameters. The deployed checkpoint is the seed with the median validation score."""
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=[experiment])
    if runs.empty:
        return runs, runs, None
    cols = {"tags.mlflow.runName": "run", "tags.config": "config", "tags.version": "version",
            "params.n_params": "n_params", "params.seed": "seed", f"metrics.{metric}": "val_macro",
            "metrics.best_val_core_sam": "val_core_sam", "metrics.best_val_ndvi_mae": "val_ndvi_mae",
            "metrics.best_val_ndvi_mae_macro": "val_ndvi_mae_macro",
            "metrics.best_val_far_lit_max_change": "far_lit_change", "metrics.train_minutes": "train_min",
            "run_id": "run_id"}
    t = runs[[c for c in cols if c in runs.columns]].rename(columns=cols).dropna(subset=["val_macro"])
    t["n_params"] = t["n_params"].astype(int)
    g = t.groupby("config").agg(version=("version", "first"), seeds=("run", "size"), n_params=("n_params", "first"),
                                val_macro_mean=("val_macro", "mean"), val_macro_sd=("val_macro", "std"),
                                val_core_sam_mean=("val_core_sam", "mean"), val_ndvi_mae_mean=("val_ndvi_mae", "mean"),
                                far_lit_change=("far_lit_change", "max")).sort_values("val_macro_mean")
    eligible = g[g["far_lit_change"].fillna(1) == 0]
    pool = eligible if len(eligible) else g
    close = pool[pool["val_macro_mean"] <= pool["val_macro_mean"].iloc[0] + tol]
    cfg = close.sort_values("n_params").index[0]
    seeds = t[t["config"] == cfg].sort_values("val_macro").reset_index(drop=True)
    chosen = seeds.iloc[(len(seeds) - 1) // 2].copy()
    chosen["config"] = cfg
    return g.reset_index(), t.sort_values(["config", "seed"]).reset_index(drop=True), chosen


def compare_runs(tracking_uri="sqlite:///mlflow.db", experiment="clearsky-rice"):
    """All finished runs, best first. Selection rule (decided before looking at test):
    lowest validation core SAM among runs whose far-lit change is 0; if two runs are within 0.05 deg,
    prefer the one with the physics guarantee, then fewer parameters."""
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=[experiment])
    if runs.empty:
        return runs, None
    cols = {"tags.mlflow.runName": "run", "tags.version": "version", "params.n_params": "n_params",
            "metrics.best_val_core_sam": "val_core_sam", "metrics.best_val_ndvi_mae": "val_ndvi_mae",
            "metrics.best_val_core_ergas": "val_core_ergas", "metrics.best_val_far_lit_max_change": "far_lit_change",
            "metrics.train_minutes": "train_min", "tags.physics": "physics", "params.balance": "balance",
            "run_id": "run_id"}
    t = runs[[c for c in cols if c in runs.columns]].rename(columns=cols).dropna(subset=["val_core_sam"])
    t["n_params"] = t["n_params"].astype(int)
    t = t.sort_values("val_core_sam").reset_index(drop=True)
    eligible = t[t["far_lit_change"].fillna(1) == 0] if "far_lit_change" in t else t
    pool = eligible if len(eligible) else t
    best = pool.iloc[0]
    close = pool[pool["val_core_sam"] <= best["val_core_sam"] + 0.05]
    close = close.assign(_phys=close["physics"].astype(str).str.lower().eq("true"))
    chosen = close.sort_values(["_phys", "n_params"], ascending=[False, True]).iloc[0]
    return t, chosen


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--drop-sar", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.compare:
        t, chosen = compare_runs(a.tracking_uri)
        print(t.to_string())
        if chosen is not None:
            print(f"\nselected: {chosen['run']} ({chosen['version']}) val core SAM {chosen['val_core_sam']:.3f}")
            t.to_csv(os.path.join(a.out, "model_comparison.csv"), index=False)
        return
    df, s = evaluate(a.ckpt, a.data, a.split, a.device, a.drop_sar)
    tag = f"{s['model']}_{a.split}" + ("_nosar" if a.drop_sar else "")
    df.to_csv(os.path.join(a.out, f"per_chip_{tag}.csv"), index=False)
    with open(os.path.join(a.out, f"summary_{tag}.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    print(json.dumps(s, indent=1))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if ck.get("mlflow_run_id"):
        mlflow.set_tracking_uri(a.tracking_uri)
        with mlflow.start_run(run_id=ck["mlflow_run_id"]):
            mlflow.log_metrics({f"{a.split}_{k}": v for k, v in s.items() if isinstance(v, float)})
            mlflow.log_artifact(os.path.join(a.out, f"per_chip_{tag}.csv"))


if __name__ == "__main__":
    main()
