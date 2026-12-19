"""Training with MLflow tracking (sections 3.1 and 3.3).

    python -m clearsky.train --data data --model geo_hybrid --epochs 30
Every run logs its parameters, per-epoch train loss and validation scores, the best checkpoint and the history.
Checkpoint = lowest validation core SAM (degrees). Validation = course `val` split (scene-level, never `test`).
"""
import argparse
import json
import math
import os
import random
import time

import mlflow
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import models as M
from .data import ChipSet, chip_noise_floor, group_weights, list_split, quality_weights, sample_batch
from .losses import loss_fn
from .metrics import chip_metrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def validate(model, chipset, scale, device, drop_sar=False):
    """Mean over chips of each metric (chips with < 100 core pixels skipped)."""
    rows = []
    for it in chipset.items:
        inp = np.asarray(it.inp, np.float32).copy()
        if drop_sar and inp.shape[0] > M.N_IN:
            inp[M.N_IN:] = 0.0
        x = inp[:C.N_BANDS] * scale
        res = M.predict(model, inp, x, device)
        m = chip_metrics(res["out"], x, np.asarray(it.tgt, np.float32), inp[C.N_BANDS], np.asarray(it.valid) > 0)
        if m:
            m["land_type"] = C.chip_land_type(it.meta)
            rows.append(m)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("no validation chip has >= 100 core-shadow pixels; check the data")
    macro = df.groupby("land_type")[["core_sam", "ndvi_mae"]].mean()
    macro = macro[df.groupby("land_type").size() >= 3]              # groups with >= 3 val chips
    if macro.empty:
        macro = df[["core_sam", "ndvi_mae"]].mean().to_frame().T
    return {k: float(df[k].mean()) for k in ("core_sam", "core_ergas", "core_psnr", "ndvi_mae", "edge_sam")} | \
        {"core_sam_macro": float(macro["core_sam"].mean()), "ndvi_mae_macro": float(macro["ndvi_mae"].mean()),
         "far_lit_max_change": float(df["far_lit_max_change"].max()), "chips": len(df)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="geo_hybrid", choices=list(M.VERSIONS))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--crops-per-chip", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p-drop", type=float, default=0.25, help="SAR sensor dropout (geo_sar only)")
    ap.add_argument("--balance", default="none", choices=["none", "land_type", "region"],
                    help="group-balanced sampling (fairness mitigation)")
    ap.add_argument("--quality", action="store_true",
                    help="label-quality weighting: sample less the chips whose two dates differ more (round 2)")
    ap.add_argument("--select", default="mean", choices=["mean", "macro"],
                    help="best epoch by val core SAM averaged over chips (round 1) or over land types (round 2)")
    ap.add_argument("--exclude", default="", help="text file of scene/chip names to leave out (feedback loop)")
    ap.add_argument("--max-train", type=int, default=0, help="use only the first N training chips (0 = all)")
    ap.add_argument("--cache", default="/tmp/clearsky_cache")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    ap.add_argument("--experiment", default="clearsky-rice")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    with open(os.path.join(a.data, "meta.json")) as fh:
        meta = json.load(fh)
    scale = float(meta["scale"])
    use_sar = a.model == "geo_sar"
    tr_paths = list_split(a.data, "train")
    if a.exclude and os.path.exists(a.exclude):                       # scenes confirmed bad through user feedback
        bad = {l.strip() for l in open(a.exclude) if l.strip()}
        tr_paths = [p for p in tr_paths if not any(b in os.path.basename(p) for b in bad)]
    if a.max_train:
        tr_paths = tr_paths[:a.max_train]
    tr = ChipSet(tr_paths, scale, os.path.join(a.cache, "train"), use_sar=True)
    va = ChipSet(list_split(a.data, "val"), scale, os.path.join(a.cache, "val"), use_sar=True)
    weights = group_weights(tr, a.balance) if a.balance != "none" else None
    if a.quality:
        q = quality_weights(chip_noise_floor(tr, scale))
        weights = q if weights is None else (weights * q) / (weights * q).sum()
        print(f"  quality weights: min {q.min() * len(q):.2f} x mean, chips at the floor {(q * len(q) < 0.3).sum()}",
              flush=True)

    model = M.build(a.model, a.base).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    steps = max(1, math.ceil(len(tr) * a.crops_per_chip / a.batch))
    name = a.run_name or (f"{a.model}" + ("_q" if a.quality else "") + f"_s{a.seed}"
                          + ("" if a.balance == "none" else f"_bal-{a.balance}"))
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir, exist_ok=True)

    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment(a.experiment)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"version": M.VERSIONS[a.model] + (" + quality" if a.quality else ""),
                         "physics": a.model in M.PHYSICS, "uses_sar": use_sar,
                         "config": name.replace(f"_s{a.seed}", "")})
        mlflow.log_params({k: v for k, v in vars(a).items() if k not in ("tracking_uri", "cache", "out")} |
                          {"n_params": M.n_params(model), "train_chips": len(tr), "val_chips": len(va),
                           "steps_per_epoch": steps, "scale": scale})
        t0, best, hist = time.time(), float("inf"), []
        for ep in range(1, a.epochs + 1):
            model.train()
            tot = 0.0
            for _ in range(steps):
                I, T, V = sample_batch(tr, rng, a.batch, a.crop, True, a.p_drop if use_sar else 0.0, weights)
                inp = torch.from_numpy(I).to(a.device)
                tgt, valid = torch.from_numpy(T).to(a.device), torch.from_numpy(V).to(a.device)
                x = inp[:, :C.N_BANDS] * scale
                P = inp[:, C.N_BANDS:C.N_BANDS + 1]
                out, aux = model(inp, x)
                loss = loss_fn(out.float(), aux.float(), tgt, valid, P, a.model in M.PHYSICS)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item()
            v = validate(model, va, scale, a.device)
            row = {"epoch": ep, "train_loss": tot / steps, **{f"val_{k}": val for k, val in v.items()},
                   "minutes": (time.time() - t0) / 60}
            hist.append(row)
            mlflow.log_metrics({k: float(val) for k, val in row.items() if k != "epoch"}, step=ep)
            score = v["core_sam_macro"] if a.select == "macro" else v["core_sam"]
            if score < best:
                best = score
                M.save(model, os.path.join(out_dir, "best.pt"), a.model, a.base, scale,
                       {"epoch": ep, "val": v, "mlflow_run_id": run.info.run_id, "version": M.VERSIONS[a.model]})
            print(f"[{name}] epoch {ep:3d} loss {row['train_loss']:.4f} val core SAM {v['core_sam']:.3f} "
                  f"(macro {v['core_sam_macro']:.3f}) NDVI MAE {v['ndvi_mae']:.4f} ({row['minutes']:.1f} min)", flush=True)
        pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
        bestrow = min(hist, key=lambda r: r["val_core_sam_macro"] if a.select == "macro" else r["val_core_sam"])
        mlflow.log_metrics({"best_val_core_sam": bestrow["val_core_sam"], "best_val_ndvi_mae": bestrow["val_ndvi_mae"],
                            "best_val_core_sam_macro": bestrow["val_core_sam_macro"],
                            "best_val_ndvi_mae_macro": bestrow["val_ndvi_mae_macro"],
                            "best_val_core_ergas": bestrow["val_core_ergas"], "best_epoch": bestrow["epoch"],
                            "best_val_far_lit_max_change": bestrow["val_far_lit_max_change"],
                            "train_minutes": (time.time() - t0) / 60})
        mlflow.log_artifact(os.path.join(out_dir, "best.pt"))
        mlflow.log_artifact(os.path.join(out_dir, "history.csv"))
        print(f"[{name}] best val core SAM ({a.select}) {best:.3f} deg | run {run.info.run_id}")
    return os.path.join(out_dir, "best.pt")


if __name__ == "__main__":
    main()
