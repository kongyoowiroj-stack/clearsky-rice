"""Batch restoration for operational use: every .npz chip in a folder -> restored .npz + one summary CSV row.

Meant to run on a schedule (e.g. every Sentinel-2 revisit, 5 days) on the faculty workstation:
    python tools/batch_restore.py --ckpt runs/<run>/best.pt --in incoming/ --out restored/
The CSV also records input statistics, which tools/drift_report.py compares with the training data."""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clearsky import config as C, models as M                                     # noqa: E402
from clearsky.confidence import confidence_map, shares                             # noqa: E402
from clearsky.data import far_lit_mask, load_chip, make_input, validate_chip       # noqa: E402
from clearsky.metrics import ndvi                                                  # noqa: E402


def restore_folder(ckpt, src, dst, device="cpu"):
    model, ck = M.load(ckpt, device)
    os.makedirs(dst, exist_ok=True)
    rows = []
    for f in sorted(os.listdir(src)):
        if not f.endswith(".npz"):
            continue
        t0, row = time.perf_counter(), {"file": f}
        try:
            c = load_chip(os.path.join(src, f))
            validate_chip(c)
            inp = make_input(c, ck["scale"], use_sar=True)
            res = M.predict(model, inp, np.nan_to_num(c["x"]), device)
            out, P = res["out"], c["P"]
            L = res["aux"] if ck["name"] in M.PHYSICS else np.ones_like(out)
            conf = confidence_map(P, L, inp[M.N_IN:], x=np.nan_to_num(c["x"]), cloud_dist=c["aux"][2])
            np.savez_compressed(os.path.join(dst, f), restored=out.astype(np.float32), confidence=conf,
                                meta=json.dumps(c["meta"]))
            core, lit = P >= C.CORE_P, far_lit_mask(P)
            x = np.nan_to_num(c["x"])
            row.update({"status": "ok", "region": c["meta"].get("region", "?"), "land_type": C.chip_land_type(c["meta"]),
                        "shadow_share": float((P > C.EDGE_P).mean()),
                        "has_sar": bool(c["z"][C.SAR_MASK].any()),
                        "ndvi_before_core": float(ndvi(x)[core].mean()) if core.any() else np.nan,
                        "ndvi_after_core": float(ndvi(out)[core].mean()) if core.any() else np.nan,
                        "far_lit_changed": int((np.abs(out - x)[:, lit] > 1e-6).any(0).sum()),
                        **{f"conf_{k}": v for k, v in shares(conf).items()},
                        **{f"lit_median_{b}": float(np.median(x[i][lit])) if lit.any() else np.nan
                           for i, b in enumerate(C.BANDS)}})
        except Exception as e:                                       # one bad chip must not stop the batch
            row.update({"status": "error", "error": f"{type(e).__name__}: {e}"})
        row["ms"] = round(1000 * (time.perf_counter() - t0), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(dst, "batch_summary.csv"), index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    df = restore_folder(a.ckpt, a.src, a.dst, a.device)
    ok = df[df["status"] == "ok"]
    print(f"{len(ok)}/{len(df)} chips restored -> {a.dst}; review first: "
          f"{int((ok.get('conf_low', 0) > 0.2).sum()) if len(ok) else 0} chips with > 20% low confidence")


if __name__ == "__main__":
    main()
