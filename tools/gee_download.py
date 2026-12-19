"""Build the ClearSky-Rice dataset from Google Earth Engine (new data, independent of the PAWICH dissertation).

For every region (a 10.24 km square around a point) and rainy season (May-October):
  1. split the square into a 2 x 2 grid of 512 x 512 chips at 10 m on the local UTM grid;
  2. rank every Sentinel-2 L2A image by its Scene Classification (SCL) statistics on each chip;
  3. pair a SHADOWED image (2-40% cloud shadow, <= 30% cloud) with the nearest CLEAR image (>= 90% clear)
     taken within 15 days (up to 5 pairs per chip per season) -> input x and target;
     keep a chip if >= 60% of its pixels are valid and its shadow core has >= 100 pixels
     (invalid pixels are masked from the loss and every metric);
  4. compute the penumbra-aware shadow field P from sun-cloud geometry (shadow_field below);
  5. add Sentinel-1 GRD (VV, VH, incidence angle) from the pass nearest the shadowed date (|dt| <= 12 days);
  6. label each chip's land type from ESA WorldCover 2021 (majority class);
then split REGIONS (not chips) into train / val / test per land type, compute Sentinel-1 normalisation on train only,
and write chips in the format clearsky.data.load_chip expects.

Shadow field (written for this project):
    cloud   C   = SCL in {8, 9, 10} or s2cloudless probability > 50, dilated 2 px
    geometry G  = mean over cloud heights h in [400, 4000] m of C shifted by h * tan(zenith) / 10 m, away from the sun
    darkness D  = clip((1 - b / b_lit) / 0.5, 0, 1),   b = B8 + B11,   b_lit = median b of pixels with G < 0.05
    P           = GaussianBlur_sigma=1( D * clip(2 G + SCL_shadow, 0, 1) ),  P = 0 on cloud      (penumbra-aware)
    aux         = [G, D, distance to nearest cloud / 1 km]
"""
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy import ndimage

BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
SIZE, RES, GRID_N = 512, 10.0, 2
SCALE = 0.3                        # model input = clip(reflectance / 0.3, 0, 4)

# Regions chosen for this course project: none is a PAWICH dissertation region (check config.REGIONS if unsure).
# type = intended land type, used only to stratify the split; the label used in analysis comes from WorldCover.
REGIONS = [
    # name,                 lat,     lon,     type
    ("roiet_tungkula",      15.40,  103.60,  "rice"),
    ("surin_rice",          14.95,  103.55,  "rice"),
    ("sisaket_rice",        15.05,  104.30,  "rice"),
    ("ubon_rice",           15.20,  104.70,  "rice"),
    ("khonkaen_rice",       16.25,  102.60,  "rice"),
    ("phichit_rice",        16.35,  100.35,  "rice"),
    ("phitsanulok_rice",    16.60,  100.30,  "rice"),
    ("kamphaengphet_rice",  16.30,   99.70,  "rice"),
    ("nakhonsawan_rice",    15.95,   99.95,  "rice"),
    ("chainat_rice",        15.15,  100.15,  "rice"),
    ("chiangmai_urban",     18.79,   98.98,  "urban"),
    ("khonkaen_urban",      16.43,  102.83,  "urban"),
    ("korat_urban",         14.97,  102.10,  "urban"),
    ("udon_urban",          17.41,  102.79,  "urban"),
    ("hatyai_urban",         7.01,  100.47,  "urban"),
    ("nan_forest",          19.20,  101.08,  "forest"),
    ("thongphaphum_forest", 14.80,   98.55,  "forest"),
    ("phukradueng_forest",  16.88,  101.80,  "forest"),
    ("khaosok_forest",       8.92,   98.53,  "forest"),
    ("khitchakut_forest",   12.85,  102.15,  "forest"),
]

# Round 2 (added 15 Nov 2026): more rice, plus reservoirs/lakes for shadowed water. All of these go to TRAIN only,
# so the 4 test regions (and the val regions) of round 1 stay exactly the same and results stay comparable.
REGIONS_EXTRA = [
    ("suphanburi_rice",     14.55,  100.05,  "rice"),
    ("singburi_rice",       14.90,  100.35,  "rice"),
    ("ayutthaya_rice",      14.45,  100.40,  "rice"),
    ("lopburi_rice",        14.88,  100.55,  "rice"),
    ("yasothon_rice",       15.85,  104.10,  "rice"),
    ("mahasarakham_rice",   16.05,  103.25,  "rice"),
    ("kalasin_rice",        16.35,  103.55,  "rice"),
    ("chiangrai_rice",      19.85,   99.95,  "rice"),
    ("boraphet_water",      15.70,  100.23,  "water"),
    ("pasak_water",         14.88,  101.05,  "water"),
]

SEL = dict(shadow_min=0.02, shadow_max=0.40, cloud_max=0.30, nodata_max=0.05, clear_min=0.90,
           max_days=15, max_pairs=5, min_core_px=100, min_valid=0.60, s1_max_days=12, s1_min_cover=0.99)
WORLDCOVER = {10: "forest", 20: "shrub", 30: "grass", 40: "cropland", 50: "urban", 60: "bare", 80: "water",
              90: "wetland", 95: "mangrove", 100: "moss"}


# ======================================================================== pure functions (tested offline)
def utm_epsg(lat, lon):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def chip_grid(lat, lon, n=GRID_N, size=SIZE, res=RES):
    """Upper-left corners (x0, y1) in UTM metres of an n x n grid of chips centred on (lat, lon), snapped to 10 m."""
    from pyproj import Transformer
    epsg = utm_epsg(lat, lon)
    cx, cy = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(lon, lat)
    span = n * size * res
    X0 = math.floor((cx - span / 2) / res) * res
    Y1 = math.ceil((cy + span / 2) / res) * res
    return epsg, [(r * n + c, X0 + c * size * res, Y1 - r * size * res) for r in range(n) for c in range(n)]


def pair_images(stats, sel=SEL):
    """stats: list of dicts {id, t (ms), shadow, cloud, nodata, clear}. Returns [(shadow_id, ref_id, dt_days)],
    one pair per shadowed date, nearest clear reference within max_days, best pairs (shadow share) first."""
    by_day = {}
    for s in stats:                                   # one image per day (overlapping tiles -> least nodata)
        d = datetime.fromtimestamp(s["t"] / 1000, timezone.utc).date()
        if d not in by_day or s["nodata"] < by_day[d]["nodata"]:
            by_day[d] = s
    imgs = list(by_day.values())
    refs = [s for s in imgs if s["clear"] >= sel["clear_min"] and s["nodata"] <= 0.02]
    shad = [s for s in imgs if sel["shadow_min"] <= s["shadow"] <= sel["shadow_max"]
            and s["cloud"] <= sel["cloud_max"] and s["nodata"] <= sel["nodata_max"]]
    pairs = []
    for s in sorted(shad, key=lambda s: -s["shadow"]):
        cand = [(abs(r["t"] - s["t"]) / 864e5, r) for r in refs if 0.5 < abs(r["t"] - s["t"]) / 864e5 <= sel["max_days"]]
        if cand:
            dt, r = min(cand, key=lambda c: c[0])
            pairs.append((s["id"], r["id"], round(dt, 2)))
        if len(pairs) >= sel["max_pairs"]:
            break
    return pairs


def cloud_mask(scl, cloud_prob=None):
    c = np.isin(scl, [8, 9, 10])
    if cloud_prob is not None:
        c |= cloud_prob > 50
    return ndimage.binary_dilation(c, iterations=2)


def shadow_field(x, scl, cloud_prob, sun_az, sun_zen, res=RES, heights=np.linspace(400, 4000, 10)):
    """Penumbra-aware shadow field P (H, W) in [0, 1] and aux (3, H, W). x = reflectance (6, H, W)."""
    C = cloud_mask(scl, cloud_prob)
    a, tz = math.radians(sun_az), math.tan(math.radians(sun_zen))
    G = np.zeros(scl.shape, np.float32)
    for h in heights:                                 # shadow falls away from the sun
        d = h * tz / res
        G += ndimage.shift(C.astype(np.float32), (math.cos(a) * d, -math.sin(a) * d), order=1, cval=0.0)
    G = np.clip(G / len(heights), 0, 1)
    G[C] = 0.0
    b = np.nan_to_num(x[3] + x[4])
    lit = (G < 0.05) & ~C & (b > 0)
    b_lit = float(np.median(b[lit])) if lit.sum() > 100 else float(np.median(b[b > 0])) if (b > 0).any() else 1.0
    D = np.clip((1.0 - b / max(b_lit, 1e-4)) / 0.5, 0, 1).astype(np.float32)
    S = (scl == 3).astype(np.float32)
    P = ndimage.gaussian_filter(D * np.clip(2 * G + S, 0, 1), 1.0)
    P[C] = 0.0
    dist = ndimage.distance_transform_edt(~C) * res / 1000.0 if C.any() else np.ones_like(G)
    aux = np.stack([G, D, np.clip(dist, 0, 1)]).astype(np.float32)
    return np.clip(P, 0, 1).astype(np.float32), aux, C


def s1_raw_to_features(vv_db, vh_db, angle, valid, dt_days, stats, box=5, t_days=6.0):
    """Sentinel-1 features Z (6, H, W): [m zVV, m zVH, m z(VH-VV), m z(theta), m, m tau] (PAWICH-SAR design A3)."""
    H, W = valid.shape
    if not np.isfinite(dt_days) or abs(dt_days) > SEL["s1_max_days"] or not valid.any():
        return np.zeros((6, H, W), np.float32)
    m = valid.astype(bool)

    def boxdb(db):
        lin = np.where(m, 10 ** (np.nan_to_num(db, nan=-30.0) / 10), 0.0)
        w = ndimage.uniform_filter(m.astype(np.float32), box, mode="nearest")
        s = ndimage.uniform_filter(lin.astype(np.float32), box, mode="nearest")
        return 10 * np.log10(np.maximum(s / np.maximum(w, 1e-6), 1e-6)), w > 0.5

    vv, m1 = boxdb(vv_db)
    vh, m2 = boxdb(vh_db)
    m = m & m1 & m2
    ang = np.nan_to_num(angle, nan=float(np.nanmean(angle)) if np.isfinite(angle).any() else 37.5)
    z = lambda v, k: (v - stats[k][0]) / stats[k][1]
    mf = m.astype(np.float32)
    Z = np.stack([mf * z(vv, "vv"), mf * z(vh, "vh"), mf * z(vh - vv, "r"), mf * z(ang, "a"), mf,
                  mf * math.exp(-abs(dt_days) / t_days)])
    return np.nan_to_num(Z).astype(np.float32)


def split_regions(regions, seed=2026, shares=(0.6, 0.2, 0.2)):
    """Whole regions go to one split, stratified by intended land type (spatial hold-out)."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind in sorted({r[3] for r in regions}):
        names = sorted(r[0] for r in regions if r[3] == kind)
        rng.shuffle(names)
        n = len(names)
        n_val = max(1, round(n * shares[1])) if n >= 3 else 0
        n_test = max(1, round(n * shares[2])) if n >= 3 else 0
        for i, nm in enumerate(names):
            out[nm] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return out


def assign_splits(regions, extra_train=(), prior=None, seed=2026):
    """Split of every region. Regions already split in an earlier run (prior = meta.json 'region_split') keep their
    split, so adding data never moves a chip into or out of val/test; extra regions always go to train."""
    prior = dict(prior or {})
    base = [r for r in regions if r[0] not in {e[0] for e in extra_train}]
    out = split_regions(base, seed)
    out.update({k: v for k, v in prior.items() if k in out})
    out.update({e[0]: "train" for e in extra_train})
    return out


# ======================================================================== Earth Engine part (needs ee)
def _retry(fn, tries=6):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(min(60, 3 * 2 ** i))


def _grid(epsg, x0, y1, size=SIZE, res=RES):
    return {"crsCode": f"EPSG:{epsg}", "dimensions": {"width": size, "height": size},
            "affineTransform": {"scaleX": res, "shearX": 0, "translateX": float(x0),
                                "shearY": 0, "scaleY": -res, "translateY": float(y1)}}


def _pixels(img, grid, bands, dtype="float"):
    import ee
    out = {}
    for b in bands:
        one = img.select([b])
        one = one.toFloat().unmask(-9999) if dtype == "float" else one.unmask(0).toInt16()
        a = _retry(lambda: ee.data.computePixels({"expression": one, "fileFormat": "NUMPY_NDARRAY", "grid": grid}))
        v = np.asarray(a[b], np.float32)
        if dtype == "float":
            v[v <= -9998] = np.nan
        out[b] = v
    return out


def _chip_geom(epsg, x0, y1):
    import ee
    return ee.Geometry.Rectangle([x0, y1 - SIZE * RES, x0 + SIZE * RES, y1], ee.Projection(f"EPSG:{epsg}"), False)


def scene_stats(geom, start, end):
    """SCL shares of every Sentinel-2 L2A image over one chip."""
    import ee
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom).filterDate(start, end)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80)))

    def add(img):
        scl = img.select("SCL").unmask(0)
        parts = ee.Image.cat([scl.eq(3).rename("shadow"), scl.eq(8).Or(scl.eq(9)).Or(scl.eq(10)).rename("cloud"),
                              scl.lte(1).rename("nodata"), scl.gte(4).And(scl.lte(6)).rename("clear")])
        st = parts.reduceRegion(ee.Reducer.mean(), geom, 20, maxPixels=1e8)
        return img.set(st)

    keys = ["system:index", "system:time_start", "shadow", "cloud", "nodata", "clear",
            "MEAN_SOLAR_AZIMUTH_ANGLE", "MEAN_SOLAR_ZENITH_ANGLE"]
    rows = _retry(lambda: col.map(add).reduceColumns(ee.Reducer.toList(len(keys)), keys).get("list").getInfo())
    return [dict(id=r[0], t=r[1], shadow=r[2] or 0, cloud=r[3] or 0, nodata=r[4] if r[4] is not None else 1,
                 clear=r[5] or 0, az=r[6], zen=r[7]) for r in rows]


def fetch_s2(s2id, epsg, x0, y1, with_prob=False):
    import ee
    img = ee.Image(f"COPERNICUS/S2_SR_HARMONIZED/{s2id}")
    g = _grid(epsg, x0, y1)
    refl = _pixels(img.select(BANDS).resample("bilinear"), g, BANDS, "int")
    x = np.stack([refl[b] for b in BANDS]) / 10000.0
    scl = _pixels(img, g, ["SCL"], "int")["SCL"].astype(np.uint8)
    prob = None
    if with_prob:
        try:
            prob = _pixels(ee.Image(f"COPERNICUS/S2_CLOUD_PROBABILITY/{s2id}"), g, ["probability"], "int")["probability"]
        except Exception:
            prob = None
    return x.astype(np.float32), scl, prob


def fetch_s1(epsg, x0, y1, t_ms):
    """Nearest Sentinel-1 IW VV+VH pass covering >= 99% of the chip within 12 days, or None."""
    import ee
    geom, day = _chip_geom(epsg, x0, y1), 864e5
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(geom)
           .filterDate(int(t_ms - SEL["s1_max_days"] * day), int(t_ms + (SEL["s1_max_days"] + 1) * day))
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
           .filter(ee.Filter.eq("resolution_meters", 10)))
    keys = ["system:index", "system:time_start", "relativeOrbitNumber_start", "platform_number"]
    rows = _retry(lambda: col.reduceColumns(ee.Reducer.toList(4), keys).get("list").getInfo())
    passes = {}
    for idx, t, orb, plat in rows:
        k = (datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y%m%d"), orb, plat)
        passes.setdefault(k, {"ids": [], "t": [], "platform": plat, "orbit": orb})
        passes[k]["ids"].append(idx)
        passes[k]["t"].append(t)
    g = _grid(epsg, x0, y1)
    for p in sorted(passes.values(), key=lambda p: abs(np.mean(p["t"]) - t_ms)):
        img = ee.ImageCollection([ee.Image("COPERNICUS/S1_GRD/" + i).resample("bilinear") for i in p["ids"]]).mosaic()
        a = _pixels(img, g, ["VV", "VH", "angle"])
        valid = np.isfinite(a["VV"]) & np.isfinite(a["VH"]) & (a["VV"] > -40) & (a["VH"] > -45)
        if valid.mean() >= SEL["s1_min_cover"]:
            return {"vv": a["VV"], "vh": a["VH"], "angle": a["angle"], "valid": valid,
                    "dt_days": (np.mean(p["t"]) - t_ms) / day, "platform": p["platform"], "ids": p["ids"]}
    return None


def worldcover_type(epsg, x0, y1):
    import ee
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    m = _pixels(wc, _grid(epsg, x0, y1), ["Map"], "int")["Map"].astype(int)
    vals, cnt = np.unique(m[m > 0], return_counts=True)
    if not len(vals):
        return "unknown", {}
    share = {WORLDCOVER.get(int(v), str(v)): round(float(c / cnt.sum()), 3) for v, c in zip(vals, cnt)}
    return WORLDCOVER.get(int(vals[np.argmax(cnt)]), "other"), share


def build_chip(region, kind, k, epsg, x0, y1, sh, ref, dt_ref, s_stats):
    """Download one shadowed/reference pair on one chip and return the arrays, or None if it fails the checks."""
    x, scl, prob = fetch_s2(sh, epsg, x0, y1, with_prob=True)
    tgt, scl_t, _ = fetch_s2(ref, epsg, x0, y1)
    P, aux, C = shadow_field(x, scl, prob, s_stats["az"], s_stats["zen"])
    valid = (~C & np.isin(scl_t, [4, 5, 6]) & np.isfinite(x).all(0) & np.isfinite(tgt).all(0)
             & (x.max(0) > 0) & (tgt.max(0) > 0))
    core = (P >= 0.5) & valid
    if valid.mean() < SEL["min_valid"] or core.sum() < SEL["min_core_px"]:
        return None
    s1 = fetch_s1(epsg, x0, y1, s_stats["t"])
    lt, share = worldcover_type(epsg, x0, y1)
    H, W = P.shape
    meta = {"region": region, "intended_type": kind, "land_type": lt, "worldcover_share": share, "chip_k": k,
            "scene": f"{region}_{sh[:8]}", "s2_shadow_id": sh, "s2_reference_id": ref, "reference_dt_days": dt_ref,
            "s2_date": sh[:8], "sun_azimuth": s_stats["az"], "sun_zenith": s_stats["zen"], "epsg": epsg,
            "x0": x0, "y1": y1, "has_sar": s1 is not None, "dt_days": round(float(s1["dt_days"]), 2) if s1 else None,
            "s1_platform": s1["platform"] if s1 else None, "core_px": int(core.sum()),
            "valid_frac": round(float(valid.mean()), 4), "source": "Google Earth Engine (new download)"}
    arrays = dict(x=np.nan_to_num(x).astype(np.float16), target=np.nan_to_num(tgt).astype(np.float16),
                  P=P.astype(np.float16), aux=aux.astype(np.float16), valid=valid.astype(np.uint8),
                  s1_vv=(s1["vv"] if s1 else np.full((H, W), np.nan)).astype(np.float16),
                  s1_vh=(s1["vh"] if s1 else np.full((H, W), np.nan)).astype(np.float16),
                  s1_angle=(s1["angle"] if s1 else np.full((H, W), np.nan)).astype(np.float16),
                  s1_valid=(s1["valid"] if s1 else np.zeros((H, W), bool)).astype(np.uint8))
    return arrays, meta


def download(out, regions=REGIONS, years=(2021, 2022, 2023, 2024, 2025), months=(5, 10), log=print):
    """Resume-safe main loop. Writes out/raw/<chip>.npz and out/progress.json."""
    os.makedirs(os.path.join(out, "raw"), exist_ok=True)
    prog_path = os.path.join(out, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"done": [], "chips": []}
    t0 = time.time()
    for region, lat, lon, kind in regions:
        epsg, grid = chip_grid(lat, lon)
        for year in years:
            for k, x0, y1 in grid:
                key = f"{region}|{year}|{k}"
                if key in prog["done"]:
                    continue
                start, end = f"{year}-{months[0]:02d}-01", f"{year}-{months[1]:02d}-{31 if months[1] in (1, 3, 5, 7, 8, 10, 12) else 30}"
                try:
                    stats = scene_stats(_chip_geom(epsg, x0, y1), start, end)
                    by_id = {s["id"]: s for s in stats}
                    n_new = 0
                    for sh, ref, dt in pair_images(stats):
                        name = f"{region}_{sh[:15]}_k{k}.npz"
                        if name in prog["chips"]:
                            continue
                        res = build_chip(region, kind, k, epsg, x0, y1, sh, ref, dt, by_id[sh])
                        if res is None:
                            continue
                        arrays, meta = res
                        np.savez_compressed(os.path.join(out, "raw", name), meta=json.dumps(meta), **arrays)
                        prog["chips"].append(name)
                        n_new += 1
                    log(f"{region:22s} {year} chip {k}: {len(stats):3d} images, {n_new} new chips "
                        f"(total {len(prog['chips'])}, {(time.time() - t0) / 60:.1f} min)")
                except Exception as e:
                    log(f"{region} {year} chip {k}: ERROR {type(e).__name__}: {e} (will retry next run)")
                    continue
                prog["done"].append(key)
                json.dump(prog, open(prog_path, "w"))
    return prog


def finalize(out, regions=REGIONS, seed=2026, samples_dir=None, extra_train=()):
    """Spatial split, Sentinel-1 statistics on TRAIN only, final chips in clearsky format, meta.json, samples.
    The split of regions from an earlier finalize is read back from meta.json and kept (frozen val/test)."""
    import pandas as pd
    raw = sorted(f for f in os.listdir(os.path.join(out, "raw")) if f.endswith(".npz"))
    prior_path = os.path.join(out, "meta.json")
    prior = json.load(open(prior_path)).get("region_split") if os.path.exists(prior_path) else None
    split_of = assign_splits(list(regions) + [e for e in extra_train if e not in regions], extra_train, prior, seed)
    metas = {f: json.loads(str(np.load(os.path.join(out, "raw", f))["meta"])) for f in raw}
    train = [f for f in raw if split_of.get(metas[f]["region"]) == "train"]
    acc = {k: [] for k in ("vv", "vh", "r", "a")}
    rng = np.random.default_rng(0)
    ident = {k: [0.0, 1.0] for k in acc}
    for f in train:                                   # statistics from train chips only
        z = np.load(os.path.join(out, "raw", f))
        if not z["s1_valid"].any():
            continue
        feats = s1_raw_to_features(z["s1_vv"].astype(np.float32), z["s1_vh"].astype(np.float32),
                                   z["s1_angle"].astype(np.float32), z["s1_valid"] > 0, 0.0, ident)
        m = feats[4] > 0
        idx = rng.choice(np.flatnonzero(m), size=min(20000, int(m.sum())), replace=False)
        for i, k in enumerate(("vv", "vh", "r", "a")):
            acc[k].append(feats[i].ravel()[idx])
    stats = {k: [float(np.mean(np.concatenate(v))), float(np.std(np.concatenate(v)) + 1e-6)] if v else [0.0, 1.0]
             for k, v in acc.items()}
    os.makedirs(os.path.join(out, "chips"), exist_ok=True)
    rows = []
    for f in raw:
        z = np.load(os.path.join(out, "raw", f))
        meta = metas[f]
        dt = meta["dt_days"] if meta["has_sar"] else float("nan")
        Z = s1_raw_to_features(z["s1_vv"].astype(np.float32), z["s1_vh"].astype(np.float32),
                               z["s1_angle"].astype(np.float32), z["s1_valid"] > 0,
                               float(dt) if dt is not None else float("nan"), stats)
        meta["split"] = split_of.get(meta["region"], "train")
        np.savez_compressed(os.path.join(out, "chips", f), x=z["x"], target=z["target"], P=z["P"], aux=z["aux"],
                            valid=z["valid"], z=Z.astype(np.float16), meta=json.dumps(meta))
        rows.append({"file": f, **{k: v for k, v in meta.items() if not isinstance(v, dict)}})
    man = pd.DataFrame(rows)
    man.to_csv(os.path.join(out, "manifest.csv"), index=False)
    splits = {s: sorted(man[man["split"] == s]["file"]) for s in ("train", "val", "test")}
    json.dump(splits, open(os.path.join(out, "splits.json"), "w"), indent=1)
    json.dump({"scale": SCALE, "bands": BANDS, "s1_stats_train_only": stats, "region_split": split_of,
               "source": "Google Earth Engine: S2_SR_HARMONIZED, S2_CLOUD_PROBABILITY, S1_GRD, ESA WorldCover v200",
               "selection": SEL, "created": datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    if samples_dir:
        write_samples(out, man, samples_dir)
    return man, splits


def write_samples(out, man, samples_dir):
    import shutil
    os.makedirs(samples_dir, exist_ok=True)
    test = man[man["split"] == "test"].sort_values("core_px", ascending=False)
    picks = {}
    if (test["has_sar"]).any():
        picks["sample_sar_dark"] = test[test["has_sar"]].iloc[0]["file"]
    if (~test["has_sar"]).any():
        picks["sample_nosar"] = test[~test["has_sar"]].iloc[0]["file"]
    rest = test[~test["file"].isin(picks.values())]
    if len(rest):
        picks["sample_light_shadow"] = rest.iloc[-1]["file"]
    for f in os.listdir(samples_dir):
        if f.startswith("sample_") and f.endswith(".npz"):
            os.remove(os.path.join(samples_dir, f))
    for k, f in picks.items():
        shutil.copy(os.path.join(out, "chips", f), os.path.join(samples_dir, k + ".npz"))
    if "sample_nosar" not in picks and len(test):
        # Every test chip has a Sentinel-1 pass within 12 days, so the "no SAR" scenario uses a test chip with its
        # SAR block removed (z = 0), which is exactly what the system receives when no pass is available.
        f = (rest.iloc[0] if len(rest) else test.iloc[0])["file"]
        z = np.load(os.path.join(out, "chips", f))
        meta = json.loads(str(z["meta"]))
        meta.update(has_sar=False, dt_days=None, s1_platform=None,
                    note="Sentinel-1 removed for the no-SAR demo (every test chip has a pass within 12 days)")
        arrays = {k: z[k] for k in z.files if k != "meta"}
        arrays["z"] = np.zeros_like(arrays["z"])
        np.savez_compressed(os.path.join(samples_dir, "sample_nosar.npz"), meta=json.dumps(meta), **arrays)
        picks["sample_nosar"] = f + " (SAR removed)"
    np.savez(os.path.join(samples_dir, "bad_bands.npz"), x=np.zeros((4, 64, 64), np.float32),
             P=np.zeros((64, 64), np.float32))
    return picks
