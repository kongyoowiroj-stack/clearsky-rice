"""Per-pixel confidence for restored shadow pixels (SPEC-3). 0 = not restored (outside the gate, or a cloud pixel),
1 = low, 2 = medium, 3 = high. A rule, not a learned model; calibrate() checks that low > medium > high error.

Two rules:
  round 1 (x and cloud_dist not given): high = penumbra or timely SAR, low = dark core without SAR or very strong
      brightening, medium = the rest of the gate.
  round 2 (x given; chosen on VALIDATION after the round-2 training, disclosed in the report):
      the round-1 'medium' set was tiny (<0.1 % of gate pixels) and had the HIGHEST error, so it is merged into low;
      shadowed open water (MNDWI > 0) is low; the 30 m rim next to a cloud is medium; cloud pixels themselves are 0
      (they are clouds, not shadow, and have no reference to check against)."""
import numpy as np

from . import config as C
from .data import gate

LEVELS = {1: "low", 2: "medium", 3: "high"}


WATER_MNDWI = 0.0      # MNDWI = (B3 - B11) / (B3 + B11) > 0: open water (ratio of two bands, so robust to shadow)
CLOUD_RIM_KM = 0.03    # pixels within 30 m (3 px) of a cloud: the cloud mask was dilated there


def _round1(P, L, z):
    G = gate(P)
    has_sar = z[C.SAR_MASK] > 0.5
    tau = z[C.SAR_MASK + 1]                       # m * exp(-|dt| / 6)
    L_min = L.min(0)                              # strongest brightening over bands
    high = G & ((P < C.CORE_P) | (has_sar & (tau >= np.exp(-1.0)) & (L_min > 0.2)))
    low = G & (((P >= 0.9) & ~has_sar) | (L_min <= 0.2))
    return G, high, low


def confidence_map(P, L, z, dt_days=None, x=None, cloud_dist=None):
    G, high, low = _round1(P, L, z)
    conf = np.zeros(P.shape, np.uint8)
    if x is None:                                  # round-1 rule (unchanged, keeps round-1 results reproducible)
        conf[G] = 2
        conf[high] = 3
        conf[low] = 1
        return conf
    g, sw = np.nan_to_num(x[1]), np.nan_to_num(x[4])
    water = G & ((g - sw) / np.maximum(g + sw, 1e-4) > WATER_MNDWI)
    low = low | (G & ~high) | water               # round-1 medium -> low; water -> low
    conf[G] = 3
    if cloud_dist is not None and np.nanmax(cloud_dist) > 0:     # aux present (all-zero aux = not available)
        cd = np.nan_to_num(cloud_dist, nan=1e9)
        conf[G & (cd > 0) & (cd <= CLOUD_RIM_KM)] = 2
        conf[low] = 1
        conf[G & (cd <= 0)] = 0
    else:
        conf[low] = 1
    return conf


def shares(conf, field_mask=None):
    m = conf > 0 if field_mask is None else (conf > 0) & field_mask
    tot = max(int(m.sum()), 1)
    return {LEVELS[k]: float(((conf == k) & m).sum() / tot) for k in (1, 2, 3)}


def calibrate(records, min_px=1):
    """records: list of (conf_map, per-pixel angular error map in degrees). Returns mean error per level and
    whether the ordering low > medium > high holds over the levels that have at least min_px checked pixels
    (an empty level is reported as NaN and skipped instead of making the check fail)."""
    err = {k: [] for k in (1, 2, 3)}
    for conf, e in records:
        for k in err:
            sel = (conf == k) & np.isfinite(e)
            if sel.any():
                err[k].append(e[sel])
    n = {k: int(sum(v.size for v in err[k])) for k in err}
    mean = {LEVELS[k]: float(np.concatenate(v).mean()) if n[k] >= min_px else float("nan") for k, v in err.items()}
    seq = [mean[LEVELS[k]] for k in (1, 2, 3) if n[k] >= min_px]
    ok = len(seq) >= 2 and all(a > b for a, b in zip(seq, seq[1:]))
    return mean, ok


def pixel_sam_deg(out, ref):
    out, ref = out.astype(np.float64), ref.astype(np.float64)
    cos = (out * ref).sum(0) / (np.linalg.norm(out, axis=0) * np.linalg.norm(ref, axis=0) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))
