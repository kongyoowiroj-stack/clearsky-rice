"""Paired comparisons on the SAME test chips (round 2): is configuration A really better than B?

For every chip the error of a configuration is first averaged over its seeds (seed noise), then the two
configurations are compared chip by chip with the Wilcoxon signed-rank test; p-values of all comparisons
against the selected configuration are Holm-corrected. The mean difference gets a bootstrap 95% CI over chips."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def per_chip_means(frames, metric="core_sam"):
    """frames: {config: [per-chip DataFrame of each seed]} -> DataFrame chip x config (mean over seeds)."""
    cols = {}
    for cfg, dfs in frames.items():
        cols[cfg] = pd.concat([d.set_index("file")[metric] for d in dfs], axis=1).mean(axis=1)
    return pd.DataFrame(cols).dropna()


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_report(table, ref, n_boot=5000, seed=0):
    """table: chip x config errors; ref: the selected configuration. One row per other configuration."""
    rng = np.random.default_rng(seed)
    rows = []
    for cfg in table.columns:
        if cfg == ref:
            continue
        d = (table[cfg] - table[ref]).to_numpy()                 # > 0 means ref is better
        boot = [rng.choice(d, d.size, replace=True).mean() for _ in range(n_boot)]
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append({"vs": cfg, "chips": int(d.size), "mean_diff": float(d.mean()),
                     "ci95_low": float(np.percentile(boot, 2.5)), "ci95_high": float(np.percentile(boot, 97.5)),
                     "ref_better_share": float((d > 0).mean()), "p_wilcoxon": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_wilcoxon"])
    return out
