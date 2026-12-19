"""Data loading, preprocessing and exploration.

Chip file (.npz, written by tools/gee_download.py or tools/make_synthetic.py):
    x       float16/32 (6, H, W)  observed reflectance with cloud shadow (B2 B3 B4 B8 B11 B12)
    target  float16/32 (6, H, W)  clear-sky reference of the same place (<= 15 days apart)
    P       float16/32 (H, W)     penumbra-aware shadow field from sun-cloud geometry, 0..1
    aux     float16/32 (3, H, W)  geometry likelihood G, darkness D, distance to cloud (km, <= 1)
    valid   uint8      (H, W)     1 = usable pixel in both images
    z       float16    (6, H, W)  Sentinel-1 features (all zero when SAR is missing)
    meta    json string           region, scene, s2_date, has_sar, dt_days
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- loading
def load_chip(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    H, W = z["P"].shape
    chip = {
        "x": z["x"].astype(np.float32),
        "target": z["target"].astype(np.float32) if "target" in z.files else None,
        "P": z["P"].astype(np.float32),
        "aux": z["aux"].astype(np.float32) if "aux" in z.files else np.zeros((3, H, W), np.float32),
        "valid": (z["valid"] > 0) if "valid" in z.files else np.ones((H, W), bool),
        "z": z["z"].astype(np.float32) if "z" in z.files else np.zeros((C.N_SAR, H, W), np.float32),
        "meta": meta,
        "path": path,
    }
    return chip


def validate_chip(chip, max_side=1024, max_nodata=0.05):
    """Raise ValueError(code, message) for inputs the system must refuse (SPEC-6)."""
    x, P = chip["x"], chip["P"]
    if x.ndim != 3 or x.shape[0] != C.N_BANDS:
        raise ValueError("INVALID_BANDS", f"x must have shape (6, H, W); got {tuple(x.shape)}")
    if P.shape != x.shape[1:]:
        raise ValueError("SHAPE_MISMATCH", f"P has shape {tuple(P.shape)}, x has {tuple(x.shape[1:])}")
    if chip["aux"].shape != (3,) + P.shape:
        raise ValueError("SHAPE_MISMATCH", f"aux must be (3, H, W); got {tuple(chip['aux'].shape)}")
    if chip["z"].shape != (C.N_SAR,) + P.shape:
        raise ValueError("SHAPE_MISMATCH", f"z must be (6, H, W); got {tuple(chip['z'].shape)}")
    if max(P.shape) > max_side or min(P.shape) < 32:
        raise ValueError("SIZE_OUT_OF_RANGE", f"chip side must be 32..{max_side} px; got {tuple(P.shape)}")
    # no-data = the INPUT image has no reading (NaN or all bands 0). chip["valid"] is not used here: it also
    # marks clouds and pixels that are unusable in the clear REFERENCE, which only matter for training/metrics.
    bad = ~np.isfinite(x).all(0) | (np.nan_to_num(x).max(0) <= 0)
    if bad.mean() > max_nodata:
        raise ValueError("TOO_MUCH_NODATA", f"{100 * bad.mean():.1f}% of pixels have no data (limit 5%)")
    if (P < 0).any() or (P > 1).any():
        raise ValueError("INVALID_SHADOW_FIELD", "P must be in [0, 1]")


# ---------------------------------------------------------------- preprocessing
def make_input(chip, scale, use_sar=True, drop_sar=False):
    """Network input [clip(x / scale, 0, 4), P, aux, (z)] as float32 (C, H, W).
    drop_sar=True zeroes the SAR block (no SAR available / sensor dropout)."""
    x = np.nan_to_num(chip["x"], nan=0.0)
    parts = [np.clip(x / scale, 0.0, 4.0), chip["P"][None], chip["aux"]]
    if use_sar:
        parts.append(np.zeros_like(chip["z"]) if drop_sar else chip["z"])
    return np.concatenate(parts, 0).astype(np.float32)


def pad16(a):
    """Reflect-pad the last two axes to a multiple of 16 (the U-Net halves the size 4 times)."""
    H, W = a.shape[-2:]
    ph, pw = (-H) % 16, (-W) % 16
    if ph == 0 and pw == 0:
        return a, (H, W)
    pad = [(0, 0)] * (a.ndim - 2) + [(0, ph), (0, pw)]
    return np.pad(a, pad, mode="reflect"), (H, W)


def gate(P, dil=C.DIL):
    """Shadow gate G: (P > 0.02) dilated by `dil` pixels."""
    from scipy import ndimage
    return ndimage.maximum_filter((P > 0.02).astype(np.uint8), size=2 * dil + 1) > 0


def far_lit_mask(P, dil=C.DIL):
    return (~gate(P, dil)) & (P == 0)


# ---------------------------------------------------------------- dataset in memory-mapped form
@dataclass
class Item:
    inp: np.ndarray     # (C, H, W) float16 memmap
    tgt: np.ndarray     # (6, H, W) float16 memmap
    valid: np.ndarray   # (H, W) uint8 memmap
    meta: dict
    path: str


class ChipSet:
    """Chips of one split, cached once as float16 memory-mapped .npy files so RAM stays small."""

    def __init__(self, paths, scale, cache_dir, use_sar=True):
        self.items = []
        os.makedirs(cache_dir, exist_ok=True)
        for i, p in enumerate(paths):
            stem = os.path.join(cache_dir, os.path.basename(p)[:-4] + ("_sar" if use_sar else ""))
            if not os.path.exists(stem + ".valid.npy"):
                c = load_chip(p)
                for name, arr in (("inp", make_input(c, scale, use_sar).astype(np.float16)),
                                  ("tgt", c["target"].astype(np.float16)),
                                  ("valid", c["valid"].astype(np.uint8)),
                                  ("meta", None)):
                    if name == "meta":
                        with open(stem + ".meta.json", "w") as fh:
                            json.dump(c["meta"], fh)
                        continue
                    np.save(stem + f".{name}.tmp.npy", arr)
                    os.replace(stem + f".{name}.tmp.npy", stem + f".{name}.npy")
            with open(stem + ".meta.json") as fh:
                meta = json.load(fh)
            self.items.append(Item(np.load(stem + ".inp.npy", mmap_mode="r"), np.load(stem + ".tgt.npy", mmap_mode="r"),
                                   np.load(stem + ".valid.npy", mmap_mode="r"), meta, p))
            if (i + 1) % 200 == 0:
                print(f"  cached {i + 1}/{len(paths)} chips", flush=True)
        self.use_sar = use_sar

    def __len__(self):
        return len(self.items)


def sample_batch(chipset, rng, batch, crop, augment=True, p_drop=0.0, weights=None):
    """Random crops (multiple of 16) with D4 augmentation and sensor dropout of the SAR block."""
    I, T, V = [], [], []
    n_geo_end = C.N_BANDS + C.N_GEO
    for _ in range(batch):
        it = chipset.items[rng.choice(len(chipset), p=weights)]
        H, W = it.valid.shape
        ch, cw = min(crop, H) // 16 * 16, min(crop, W) // 16 * 16
        y0, x0 = rng.integers(H - ch + 1), rng.integers(W - cw + 1)
        inp = np.array(it.inp[:, y0:y0 + ch, x0:x0 + cw], dtype=np.float32)
        if chipset.use_sar and p_drop > 0 and rng.random() < p_drop:
            inp[n_geo_end:] = 0.0
        arrs = [inp, np.asarray(it.tgt[:, y0:y0 + ch, x0:x0 + cw], np.float32),
                np.asarray(it.valid[None, y0:y0 + ch, x0:x0 + cw], np.float32)]
        if augment:
            k, flip = int(rng.integers(4)), bool(rng.integers(2))
            arrs = [np.rot90(a, k, axes=(1, 2)) for a in arrs]
            if flip:
                arrs = [a[:, :, ::-1] for a in arrs]
        for lst, a in zip((I, T, V), arrs):
            lst.append(np.ascontiguousarray(a))
    return np.stack(I), np.stack(T), np.stack(V)


def chip_noise_floor(chipset, scale):
    """Per training chip: spectral angle (deg) between the two dates on far-lit valid pixels (see metrics.noise_floor)."""
    from .metrics import noise_floor
    out = []
    for it in chipset.items:
        inp = np.asarray(it.inp[:C.N_BANDS + 1], np.float32)
        s, _ = noise_floor(inp[:C.N_BANDS] * scale, np.asarray(it.tgt, np.float32), inp[C.N_BANDS],
                           np.asarray(it.valid) > 0)
        out.append(s)
    return np.array(out, np.float64)


def quality_weights(floor_sam, w_min=0.25):
    """Label-quality weights: a chip whose two dates differ more than the median (on unshadowed pixels) has a less
    trustworthy reference, so it is sampled less: w = clip(median / floor, w_min, 1). Chips without enough
    far-lit pixels get the median weight 1."""
    f = np.asarray(floor_sam, np.float64)
    med = np.nanmedian(f) if np.isfinite(f).any() else 1.0
    w = np.where(np.isfinite(f) & (f > 0), np.clip(med / np.maximum(f, 1e-6), w_min, 1.0), 1.0)
    return w / w.sum()


def group_weights(chipset, key="land_type", min_chips=5):
    """Sampling weights that give every group the same total weight (fairness mitigation option).
    Groups with fewer than min_chips chips (e.g. a single 'water' chip) keep their natural per-chip weight:
    up-weighting them to a full group share would make the model see the same one or two chips over and over."""
    groups = [C.chip_land_type(it.meta) if key == "land_type" else it.meta.get(key, "")
              for it in chipset.items]
    counts = pd.Series(groups).value_counts()
    big = counts[counts >= min_chips]
    n_big = int(big.sum())
    if len(big) == 0:
        return np.full(len(groups), 1.0 / len(groups))
    w = np.array([(n_big / len(big)) / counts[g] if g in big.index else 1.0 for g in groups])
    return w / w.sum()


# ---------------------------------------------------------------- splits
def list_split(data_root, split):
    with open(os.path.join(data_root, "splits.json")) as fh:
        names = json.load(fh)[split]
    return [os.path.join(data_root, "chips", n) for n in names]


# ---------------------------------------------------------------- exploration (section 3.1)
def describe(paths, split):
    """One row per chip: sizes, shadow statistics, SAR availability, band means lit vs core shadow."""
    rows = []
    for p in paths:
        c = load_chip(p)
        P, v = c["P"], c["valid"]
        core, lit = (P >= C.CORE_P) & v, (P == 0) & v
        r = {"file": os.path.basename(p), "split": split, "region": c["meta"].get("region", "?"),
             "land_type": C.chip_land_type(c["meta"]), "scene": c["meta"].get("scene", "?"),
             "H": P.shape[0], "W": P.shape[1], "dtype_x": str(np.load(p)["x"].dtype),
             "valid_frac": float(v.mean()), "shadow_frac": float((P > C.EDGE_P).mean()),
             "core_frac": float((P >= C.CORE_P).mean()), "mean_P_shadow": float(P[P > C.EDGE_P].mean()) if (P > C.EDGE_P).any() else 0.0,
             "has_sar": bool(c["meta"].get("has_sar", bool(c["z"][C.SAR_MASK].any()))),
             "dt_days": c["meta"].get("dt_days", np.nan)}
        for b, name in enumerate(C.BANDS):
            r[f"{name}_lit"] = float(c["x"][b][lit].mean()) if lit.any() else np.nan
            r[f"{name}_core"] = float(c["x"][b][core].mean()) if core.any() else np.nan
            r[f"{name}_core_target"] = float(c["target"][b][core].mean()) if core.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def eda_summary(df):
    """Text summary used in the report: counts per split / land type, shadow and SAR statistics."""
    out = {
        "chips_per_split": df["split"].value_counts().to_dict(),
        "chips_per_land_type": df.groupby(["split", "land_type"]).size().unstack(fill_value=0).to_dict(),
        "shadow_frac_median": float(df["shadow_frac"].median()),
        "core_frac_median": float(df["core_frac"].median()),
        "sar_available_share": float(df["has_sar"].mean()),
        "core_darkening_ratio_by_band": {b: float((df[f"{b}_core"] / df[f"{b}_core_target"]).median())
                                         for b in C.BANDS},
    }
    return out
