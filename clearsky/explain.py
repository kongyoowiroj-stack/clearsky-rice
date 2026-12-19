"""Explainability (section 3.4) and prediction reasoning (section 3.5).

Quantity explained: the mean NDVI of the restored image inside the core shadow (the number the analyst uses).
  * Global (3.4): Integrated Gradients (Sundararajan et al. 2017) over validation chips, summed per input channel,
    shown as each channel's share of total |attribution|; plus the model's own physics decomposition
    (how much of the change comes from S = O / L and how much from the learned correction).
  * Local (3.5): GradientSHAP (Lundberg and Lee 2017, expected-gradients form) for one chip, against two
    reference inputs (all zeros, and a "no shadow" input where P = 0 and every band = its lit-pixel median),
    turned into a short plain-language explanation.

    python -m clearsky.explain --data data --ckpt runs/geo_hybrid_s42/best.pt --split test --cases 3
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from captum.attr import GradientShap, IntegratedGradients

from . import config as C
from . import models as M
from .confidence import confidence_map, shares
from .data import far_lit_mask, list_split, load_chip, make_input
from .metrics import ndvi


def _window(P, size=256):
    """Window of `size` px centred on the core shadow (keeps attribution cheap)."""
    H, W = P.shape
    s = min(size, H, W) // 16 * 16
    ys, xs = np.nonzero(P >= C.CORE_P)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (H // 2, W // 2)
    y0, x0 = int(np.clip(cy - s // 2, 0, H - s)), int(np.clip(cx - s // 2, 0, W - s))
    return slice(y0, y0 + s), slice(x0, x0 + s)


class CoreNDVI(torch.nn.Module):
    """f(inp) = mean NDVI of the restored image over core-shadow pixels (x is rebuilt from inp, so the
    attribution flows through the physics path too)."""

    def __init__(self, model, scale, core):
        super().__init__()
        self.model, self.scale = model, scale
        self.register_buffer("core", torch.from_numpy(core.astype(np.float32))[None, None])

    def forward(self, inp):
        x = inp[:, :C.N_BANDS] * self.scale
        out, _ = self.model(inp, x)
        nir, red = out[:, C.NIR:C.NIR + 1].clamp(min=0), out[:, C.RED:C.RED + 1].clamp(min=0)
        nd = (nir - red) / (nir + red).clamp(min=0.01)
        return (nd * self.core).sum((1, 2, 3)) / self.core.sum().clamp(min=1)


def _prep(c, scale, use_sar):
    inp = make_input(c, scale, use_sar=True)
    sy, sx = _window(c["P"])
    inp = inp[:, sy, sx]
    core = (c["P"][sy, sx] >= C.CORE_P) & c["valid"][sy, sx]
    if not use_sar:
        inp = inp[:M.N_IN]
    return inp, core, (sy, sx)


def channel_names(n):
    return C.INPUT_NAMES[:n]


def global_importance(ckpt, data, split="val", n_chips=20, device="cpu", steps=24):
    model, ck = M.load(ckpt, device)
    use_sar = ck["name"] == "geo_sar"
    ig = None
    tot = None
    used = 0
    for p in list_split(data, split):
        c = load_chip(p)
        inp, core, _ = _prep(c, ck["scale"], use_sar)
        if core.sum() < C.MIN_CORE_PIXELS:
            continue
        f = CoreNDVI(model, ck["scale"], core).to(device)
        ig = IntegratedGradients(f)
        t = torch.from_numpy(inp)[None].to(device).requires_grad_(True)
        attr = ig.attribute(t, baselines=torch.zeros_like(t), n_steps=steps, internal_batch_size=4)
        a = attr.abs().sum((0, 2, 3)).detach().cpu().numpy()
        tot = a if tot is None else tot + a
        used += 1
        if used >= n_chips:
            break
    share = tot / tot.sum()
    df = pd.DataFrame({"channel": channel_names(len(share)), "share": share}).sort_values("share", ascending=False)
    groups = {"optical bands": C.BANDS, "shadow field P": ["P"], "geometry aux": C.GEO_NAMES[1:],
              "Sentinel-1": C.SAR_NAMES}
    gdf = pd.DataFrame([{"group": g, "share": float(df[df["channel"].isin(ch)]["share"].sum())}
                        for g, ch in groups.items()])
    return df.reset_index(drop=True), gdf, used


def physics_share(ckpt, data, split="val", device="cpu", limit=50):
    """Share of the change in the core shadow made by the physics step (|S_phy - O|) vs the correction (|corr|)."""
    model, ck = M.load(ckpt, device)
    if ck["name"] not in ("geo_hybrid", "geo_sar", "geo_prior"):
        return None
    rows = []
    for p in list_split(data, split)[:limit]:
        c = load_chip(p)
        core = (c["P"] >= C.CORE_P) & c["valid"]
        if core.sum() < C.MIN_CORE_PIXELS:
            continue
        r = M.predict(model, make_input(c, ck["scale"], True), c["x"], device, parts=True)
        dp, dc = np.abs(r["s_phy"] - c["x"])[:, core].mean(), np.abs(r["corr"])[:, core].mean()
        rows.append(dp / (dp + dc + 1e-9))
    return float(np.mean(rows)) if rows else None


def explain_chip(model, ck, c, device="cpu", n_samples=16):
    """Plain-language explanation of one restored chip (section 3.5)."""
    scale, name = ck["scale"], ck["name"]
    use_sar = name == "geo_sar"
    full_inp = make_input(c, scale, use_sar=True)
    r = M.predict(model, full_inp, c["x"], device, parts=name in ("geo_hybrid", "geo_sar", "geo_prior"))
    P, v = c["P"], c["valid"]
    core = (P >= C.CORE_P) & v
    out = r["out"]
    has_sar = bool(c["z"][C.SAR_MASK].any())
    exp = {"core_pixels": int(core.sum()), "shadow_fraction": float((P > C.EDGE_P).mean()),
           "mean_P_core": float(P[core].mean()) if core.any() else 0.0, "has_sar": has_sar,
           "ndvi_before_core": float(ndvi(c["x"])[core].mean()) if core.any() else None,
           "ndvi_after_core": float(ndvi(out)[core].mean()) if core.any() else None}
    if name in M.PHYSICS and core.any():
        L = r["aux"]
        exp["mean_L_core_by_band"] = {b: float(L[i][core].mean()) for i, b in enumerate(C.BANDS)}
        exp["brightening_core"] = float((1.0 / L[:, core]).mean())
        if "corr" in r:
            dp, dc = np.abs(r["s_phy"] - c["x"])[:, core].mean(), np.abs(r["corr"])[:, core].mean()
            exp["physics_share_of_change"] = float(dp / (dp + dc + 1e-9))
        conf = confidence_map(P, L, full_inp[M.N_IN:], x=np.nan_to_num(c["x"]), cloud_dist=c["aux"][2])
        exp["confidence"] = shares(conf)
    far = far_lit_mask(P)
    exp["far_lit_pixels_changed"] = int((np.abs(out - c["x"]).max(0)[far] > 0).sum())
    # GradientSHAP on the core-shadow window
    inp, wcore, (sy, sx) = _prep(c, scale, use_sar)
    if wcore.sum() >= 20:
        f = CoreNDVI(model, scale, wcore).to(device)
        t = torch.from_numpy(inp)[None].to(device)
        lit = (P[sy, sx] == 0) & v[sy, sx]
        nos = inp.copy()
        for b in range(C.N_BANDS):
            nos[b] = np.median(inp[b][lit]) if lit.any() else inp[b].mean()
        nos[C.N_BANDS] = 0.0
        base = torch.from_numpy(np.stack([np.zeros_like(inp), nos])).to(device)
        attr = GradientShap(f).attribute(t, baselines=base, n_samples=n_samples, stdevs=0.0)
        a = attr.sum((0, 2, 3)).detach().cpu().numpy()                        # signed, per channel
        names = channel_names(len(a))
        order = np.argsort(-np.abs(a))
        tot = np.abs(a).sum() + 1e-12
        exp["top_inputs"] = [{"input": names[i], "share": float(abs(a[i]) / tot), "direction":
                              "raises NDVI" if a[i] > 0 else "lowers NDVI"} for i in order[:5]]
    exp["text"] = explanation_text(exp)
    return exp, r


def explanation_text(e):
    if not e["core_pixels"]:
        return "No core shadow in this chip: the image is returned unchanged."
    s = [f"Core shadow covers {e['core_pixels']:,} pixels (mean shadow strength P = {e['mean_P_core']:.2f})."]
    if "brightening_core" in e:
        s.append(f"The model estimated that these pixels received about {100 / e['brightening_core']:.0f}% of the "
                 f"normal light, so it brightened them about x{e['brightening_core']:.1f} on average.")
    if "physics_share_of_change" in e:
        s.append(f"{100 * e['physics_share_of_change']:.0f}% of the change came from this physical light correction "
                 f"and {100 * (1 - e['physics_share_of_change']):.0f}% from the learned correction.")
    if e.get("ndvi_before_core") is not None:
        s.append(f"NDVI in the shadow moved from {e['ndvi_before_core']:.2f} to {e['ndvi_after_core']:.2f}.")
    if e.get("top_inputs"):
        top = ", ".join(f"{t['input']} ({100 * t['share']:.0f}%, {t['direction']})" for t in e["top_inputs"][:3])
        s.append(f"Inputs that moved this NDVI most: {top}.")
    s.append("Sentinel-1 radar was available." if e["has_sar"] else "No Sentinel-1 image within 12 days.")
    if "confidence" in e:
        cf = e["confidence"]
        s.append(f"Confidence of restored pixels: high {100 * cf['high']:.0f}%, medium {100 * cf['medium']:.0f}%, "
                 f"low {100 * cf['low']:.0f}%." + (" Please review before use." if cf["low"] > 0.2 else ""))
    s.append(f"Pixels far from the shadow changed: {e['far_lit_pixels_changed']}.")
    return " ".join(s)


def pick_cases(paths, k=3):
    """Three contrasting cases: darkest shadow with SAR, light shadow (penumbra), and a chip without SAR."""
    info = []
    for p in paths:
        c = load_chip(p)
        core = (c["P"] >= C.CORE_P) & c["valid"]
        if core.sum() < C.MIN_CORE_PIXELS:
            continue
        info.append((p, float(c["P"][core].mean()), bool(c["z"][C.SAR_MASK].any())))
    if not info:
        return []
    chosen = []
    sar = [i for i in info if i[2]]
    if sar:
        chosen.append(max(sar, key=lambda i: i[1])[0])
    rest = [i for i in info if i[0] not in chosen]
    if rest:
        chosen.append(min(rest, key=lambda i: i[1])[0])
    nos = [i for i in info if not i[2] and i[0] not in chosen]
    if nos:
        chosen.append(nos[0][0])
    for i in info:
        if len(chosen) >= k:
            break
        if i[0] not in chosen:
            chosen.append(i[0])
    return chosen[:k]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cases", type=int, default=3)
    ap.add_argument("--global-chips", type=int, default=20)
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    df, gdf, used = global_importance(a.ckpt, a.data, "val", a.global_chips, a.device)
    df.to_csv(os.path.join(a.out, "global_channel_importance.csv"), index=False)
    gdf.to_csv(os.path.join(a.out, "global_group_importance.csv"), index=False)
    print(f"global importance over {used} validation chips:\n{gdf.round(3).to_string()}")
    ps = physics_share(a.ckpt, a.data, "val", a.device)
    if ps is not None:
        print(f"physics step's share of the change in core shadow (validation): {100 * ps:.0f}%")
    model, ck = M.load(a.ckpt, a.device)
    cases = []
    for p in pick_cases(list_split(a.data, a.split), a.cases):
        e, _ = explain_chip(model, ck, load_chip(p), a.device)
        e["file"] = os.path.basename(p)
        cases.append(e)
        print(f"\n[{e['file']}]\n{e['text']}")
    with open(os.path.join(a.out, "explanations.json"), "w") as fh:
        json.dump({"physics_share_val": ps, "cases": cases}, fh, indent=1)


if __name__ == "__main__":
    main()
