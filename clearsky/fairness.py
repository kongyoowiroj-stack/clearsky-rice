"""Geographic fairness (section 3.2). The "groups" are land types and regions, not people: a model that works
for rice paddies but fails in forests or towns would give some provinces worse reports than others.

Metrics, per group g (chips of that group):
    error_g        mean core SAM (deg), lower is better
    gain_g         mean (input core SAM - model core SAM): how much the model helped that group
    gap            max_g error_g - min_g error_g                 (equal-performance gap, 0 = fair)
    worst / best   ratio of worst to best group error           (1 = fair)
    gain_ratio     min_g gain_g / max_g gain_g                   (1 = every group helped equally)
95% bootstrap interval of the gap (chips resampled within each group).

    python -m clearsky.fairness --per-chip results/per_chip_geo_hybrid_test.csv --by land_type
"""
import argparse
import json

import numpy as np
import pandas as pd


def group_table(df, by="land_type", min_chips=3):
    df = df.assign(gain=df["input_core_sam"] - df["core_sam"])
    g = df.groupby(by).agg(chips=("core_sam", "size"), error=("core_sam", "mean"), gain=("gain", "mean"),
                           ndvi_mae=("ndvi_mae", "mean"), sar_share=("has_sar", "mean"))
    return g[g["chips"] >= min_chips].sort_values("error")


def fairness_report(df, by="land_type", n_boot=2000, seed=0, min_chips=3):
    t = group_table(df, by, min_chips)
    if len(t) < 2:
        return t, {"note": f"fewer than 2 groups with >= {min_chips} chips"}
    rng = np.random.default_rng(seed)
    groups = {k: v["core_sam"].to_numpy() for k, v in df.groupby(by) if len(v) >= min_chips}
    gaps = []
    for _ in range(n_boot):
        means = [rng.choice(v, size=len(v), replace=True).mean() for v in groups.values()]
        gaps.append(max(means) - min(means))
    rep = {"by": by, "groups": len(t), "gap_deg": float(t["error"].max() - t["error"].min()),
           "gap_ci95": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))],
           "worst_group": str(t["error"].idxmax()), "best_group": str(t["error"].idxmin()),
           "worst_best_ratio": float(t["error"].max() / t["error"].min()),
           "gain_ratio": float(t["gain"].min() / t["gain"].max()) if t["gain"].max() > 0 else float("nan")}
    return t, rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-chip", required=True)
    ap.add_argument("--by", default="land_type", choices=["land_type", "region", "has_sar"])
    ap.add_argument("--min-chips", type=int, default=3)
    a = ap.parse_args(argv)
    t, rep = fairness_report(pd.read_csv(a.per_chip), a.by, min_chips=a.min_chips)
    print(t.round(4).to_string())
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
