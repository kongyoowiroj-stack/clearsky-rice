"""Offline tests of the pure parts of tools/gee_download.py (no Earth Engine needed)."""
import numpy as np

import gee_download as G


def test_grid_is_snapped_and_tiles_touch():
    epsg, grid = G.chip_grid(15.40, 103.60)
    assert epsg == 32648 and len(grid) == 4
    xs = sorted({g[1] for g in grid})
    assert all(v % 10 == 0 for v in xs) and xs[1] - xs[0] == 512 * 10


def test_pairing_picks_nearest_clear_reference():
    day = 864e5
    st = [dict(id="sh", t=10 * day, shadow=0.1, cloud=0.1, nodata=0, clear=0.8),
          dict(id="far", t=40 * day, shadow=0, cloud=0, nodata=0, clear=1.0),
          dict(id="near", t=16 * day, shadow=0, cloud=0, nodata=0, clear=0.99),
          dict(id="cloudy", t=12 * day, shadow=0.1, cloud=0.6, nodata=0, clear=0.3)]
    assert G.pair_images(st) == [("sh", "near", 6.0)]


def test_shadow_falls_away_from_the_sun():
    scl = np.full((200, 200), 4, np.uint8)
    scl[90:110, 90:110] = 9                                    # a cloud in the middle
    x = np.full((6, 200, 200), 0.3, np.float32)
    P, aux, C = G.shadow_field(x, scl, None, sun_az=135.0, sun_zen=30.0, heights=np.array([1000.0]))
    geom = aux[0]
    ys, xs = np.nonzero(geom > 0.5)
    # sun in the south-east -> shadow to the north-west: smaller row and column than the cloud
    assert ys.mean() < 100 and xs.mean() < 100


def test_shadow_field_needs_darkness():
    scl = np.full((200, 200), 4, np.uint8)
    scl[90:110, 90:110] = 9
    x = np.full((6, 200, 200), 0.3, np.float32)
    P_bright, _, _ = G.shadow_field(x, scl, None, 135.0, 30.0, heights=np.array([1000.0]))
    x2 = x.copy()
    x2[:, 40:90, 40:90] *= 0.4                                 # dark area where the shadow is expected
    P_dark, _, C = G.shadow_field(x2, scl, None, 135.0, 30.0, heights=np.array([1000.0]))
    assert P_bright.max() < 0.05 and P_dark.max() > 0.5 and P_dark[C].max() == 0


def test_split_keeps_regions_whole_and_stratified():
    s = G.split_regions(G.REGIONS)
    assert set(s.values()) == {"train", "val", "test"}
    for kind in ("rice", "urban", "forest"):
        assert {s[r[0]] for r in G.REGIONS if r[3] == kind} == {"train", "val", "test"}


def test_s1_features():
    H = W = 32
    vv = np.full((H, W), -10.0, np.float32)
    vh = np.full((H, W), -17.0, np.float32)
    st = {"vv": [-10, 2], "vh": [-17, 2], "r": [-7, 1], "a": [38, 4]}
    Z = G.s1_raw_to_features(vv, vh, np.full((H, W), 38.0), np.ones((H, W), bool), 3.0, st)
    assert Z.shape == (6, H, W) and np.allclose(Z[0], 0, atol=1e-3) and Z[4].all()
    assert not G.s1_raw_to_features(vv, vh, vv, np.ones((H, W), bool), 20.0, st).any()   # too far in time


def test_samples_make_a_no_sar_chip_when_test_has_none(tmp_path):
    import json, os
    import numpy as np
    import pandas as pd
    import gee_download as G
    os.makedirs(tmp_path / "chips")
    rows = []
    for i in range(3):
        f = f"c{i}.npz"
        np.savez(tmp_path / "chips" / f, x=np.ones((6, 8, 8), np.float16), P=np.zeros((8, 8), np.float16),
                 z=np.ones((6, 8, 8), np.float16), meta=json.dumps({"has_sar": True, "region": "r"}))
        rows.append({"file": f, "split": "test", "has_sar": True, "core_px": 100 * (i + 1)})
    picks = G.write_samples(str(tmp_path), pd.DataFrame(rows), str(tmp_path / "samples"))
    z = np.load(tmp_path / "samples" / "sample_nosar.npz")
    assert "sample_nosar" in picks and not z["z"].any() and json.loads(str(z["meta"]))["has_sar"] is False


def test_extra_regions_go_to_train_and_old_splits_stay_frozen():
    import gee_download as G
    before = G.split_regions(G.REGIONS)
    after = G.assign_splits(G.REGIONS + G.REGIONS_EXTRA, G.REGIONS_EXTRA, prior=before)
    assert all(after[r[0]] == before[r[0]] for r in G.REGIONS)          # val/test regions unchanged
    assert all(after[e[0]] == "train" for e in G.REGIONS_EXTRA)
    assert len({r[0] for r in G.REGIONS + G.REGIONS_EXTRA}) == len(G.REGIONS) + len(G.REGIONS_EXTRA)
