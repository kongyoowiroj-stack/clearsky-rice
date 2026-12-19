"""Synthetic chips with the same format as the real export, for tests and for trying the pipeline without data.
Each chip: smooth random "fields", a cloud-shadow ellipse that darkens the image by a band-dependent factor,
and (for half the chips) fake SAR features correlated with the surface.  NOT for reporting results.

    python tools/make_synthetic.py --out data_synth --n 24 --size 128
"""
import argparse
import json
import os

import numpy as np
from scipy import ndimage

REGIONS = ["central_rice", "bangkok_urban", "north_forest", "northeast_rice"]


def make_chip(rng, size, region, sar):
    n = 6
    base = np.stack([ndimage.gaussian_filter(rng.random((size, size)), 4 + 2 * b) for b in range(n)])
    base = 0.03 + 0.35 * (base - base.min()) / (np.ptp(base) + 1e-6)
    base[3] += 0.15                                                       # vegetation-like NIR
    yy, xx = np.mgrid[:size, :size]
    cy, cx = rng.integers(size // 4, 3 * size // 4, 2)
    ry, rx = rng.integers(size // 8, size // 4, 2)
    d = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    P = np.clip(1.3 - d, 0, 1) ** 0.7                                     # soft penumbra
    darkness = np.array([0.55, 0.6, 0.65, 0.75, 0.8, 0.8]) * rng.uniform(0.7, 1.0)
    L = 1 - P[None] * darkness[:, None, None]
    x = base * L + rng.normal(0, 0.003, base.shape)
    target = base * rng.uniform(0.97, 1.03) + rng.normal(0, 0.003, base.shape)
    aux = np.zeros((3, size, size), np.float32)
    z = np.zeros((6, size, size), np.float32)
    if sar:
        z[0] = (base[3] - 0.3) * 8 + rng.normal(0, 0.5, (size, size))
        z[1] = (base[3] - 0.3) * 10 + rng.normal(0, 0.5, (size, size))
        z[2], z[3], z[4], z[5] = z[1] - z[0], 0.1, 1.0, np.exp(-2 / 6)
    valid = np.ones((size, size), np.uint8)
    meta = {"region": region, "scene": f"{region}_{rng.integers(1e6)}", "has_sar": bool(sar),
            "dt_days": 2.0 if sar else None, "synthetic": True}
    return dict(x=x.astype(np.float16), target=target.astype(np.float16), P=P.astype(np.float16),
                aux=aux.astype(np.float16), valid=valid, z=z.astype(np.float16), meta=json.dumps(meta))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", default=None, help="also write demo samples (+ bad_bands.npz) to this folder")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "chips"), exist_ok=True)
    names = []
    for i in range(a.n):
        name = f"synth_{i:03d}.npz"
        np.savez_compressed(os.path.join(a.out, "chips", name),
                            **make_chip(rng, a.size, REGIONS[i % len(REGIONS)], sar=i % 2 == 0))
        names.append(name)
    k1, k2 = int(a.n * 0.6), int(a.n * 0.8)
    with open(os.path.join(a.out, "splits.json"), "w") as fh:
        json.dump({"train": names[:k1], "val": names[k1:k2], "test": names[k2:]}, fh, indent=1)
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump({"scale": 1.0, "bands": ["B2", "B3", "B4", "B8", "B11", "B12"], "synthetic": True}, fh)
    print(f"wrote {a.n} synthetic chips to {a.out}")
    if a.samples:
        import shutil
        os.makedirs(a.samples, exist_ok=True)
        test = names[k2:]
        shutil.copy(os.path.join(a.out, "chips", next(n for n in test if int(n[6:9]) % 2 == 0)),
                    os.path.join(a.samples, "sample_sar_dark.npz"))
        shutil.copy(os.path.join(a.out, "chips", next(n for n in test if int(n[6:9]) % 2 == 1)),
                    os.path.join(a.samples, "sample_nosar.npz"))
        np.savez(os.path.join(a.samples, "bad_bands.npz"), x=np.zeros((4, 64, 64), np.float32),
                 P=np.zeros((64, 64), np.float32))
        print(f"wrote synthetic demo samples to {a.samples} (step 5 of BD532_data_download.ipynb replaces them with real ones)")


if __name__ == "__main__":
    main()
