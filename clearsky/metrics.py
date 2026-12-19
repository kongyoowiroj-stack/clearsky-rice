"""Evaluation metrics (same definitions as the PAWICH dissertation metrics.py, NDVI fix of 2026-11-05)."""
import numpy as np

from . import config as C
from .data import far_lit_mask


def sam_deg(out, ref, mask):
    """Mean spectral angle (degrees) over mask."""
    a, b = out[:, mask].astype(np.float64), ref[:, mask].astype(np.float64)   # float64: arccos near 1
    cos = (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).mean())


def ndvi(a):
    a = np.maximum(np.asarray(a, np.float32), 0.0)
    return np.clip((a[C.NIR] - a[C.RED]) / np.maximum(a[C.NIR] + a[C.RED], 0.01), -1.0, 1.0)


def ndvi_mae(out, ref, mask):
    ok = mask & ((ref[C.NIR] + ref[C.RED]) >= 0.01)
    if ok.sum() < 20:
        return float("nan")
    return float(np.abs(ndvi(out) - ndvi(ref))[ok].mean())


def noise_floor(x, ref, P, valid, min_px=500):
    """How different the two dates are where there is no shadow (far-lit, valid pixels): the error a perfect
    shadow restoration would still show against this reference. Returns (sam_deg, ndvi_mae) or (nan, nan)."""
    m = far_lit_mask(P) & valid
    if m.sum() < min_px:
        return float("nan"), float("nan")
    return sam_deg(x, ref, m), ndvi_mae(x, ref, m)


def ergas(out, ref, mask):
    rmse = np.sqrt(((out[:, mask] - ref[:, mask]) ** 2).mean(1))
    mu = np.maximum(ref[:, mask].mean(1), 1e-4)
    return float(100.0 * np.sqrt(((rmse / mu) ** 2).mean()))


def psnr(out, ref, mask, peak=1.0):
    mse = float(((out[:, mask] - ref[:, mask]) ** 2).mean())
    return float(10 * np.log10(peak ** 2 / max(mse, 1e-12)))


def chip_metrics(out, x, ref, P, valid):
    """All metrics for one chip; None when the core shadow is too small to score."""
    core = (P >= C.CORE_P) & valid
    if core.sum() < C.MIN_CORE_PIXELS:
        return None
    edge = (P > C.EDGE_P) & (P < C.CORE_P) & valid
    far = far_lit_mask(P) & valid
    m = {"core_px": int(core.sum()), "core_sam": sam_deg(out, ref, core), "core_ergas": ergas(out, ref, core),
         "core_psnr": psnr(out, ref, core), "ndvi_mae": ndvi_mae(out, ref, core),
         "edge_sam": sam_deg(out, ref, edge) if edge.sum() >= 20 else float("nan"),
         "far_lit_max_change": float(np.abs(out[:, far] - x[:, far]).max()) if far.any() else 0.0}
    return m
