import numpy as np

from clearsky import metrics as Mx


def test_sam_zero_for_identical(rng):
    a = rng.random((6, 32, 32)).astype(np.float32) + 0.01
    assert Mx.sam_deg(a, a, np.ones((32, 32), bool)) < 1e-2


def test_sam_ignores_brightness_scale(rng):
    a = rng.random((6, 32, 32)).astype(np.float32) + 0.01
    assert Mx.sam_deg(2.0 * a, a, np.ones((32, 32), bool)) < 1e-2      # SAM measures shape, not brightness


def test_ndvi_mae_skips_dark_and_negative_targets():
    ref = np.zeros((6, 10, 10), np.float32)
    ref[3] = -0.01                                                    # negative NIR, as in the bug of 2026-11-05
    out = np.full((6, 10, 10), 0.2, np.float32)
    assert np.isnan(Mx.ndvi_mae(out, ref, np.ones((10, 10), bool)))   # nothing usable -> NaN, not 20


def test_chip_metrics_far_lit_zero_for_identity(rng):
    x = rng.random((6, 64, 64)).astype(np.float32) + 0.01
    P = np.zeros((64, 64), np.float32)
    P[20:40, 20:40] = 0.9
    m = Mx.chip_metrics(x, x, x, P, np.ones((64, 64), bool))
    assert m["far_lit_max_change"] == 0.0 and m["core_sam"] < 1e-2


def test_ratio_baseline_undoes_a_uniform_shadow_and_keeps_far_lit():
    import numpy as np
    from clearsky.baseline import ratio_baseline
    rng = np.random.default_rng(0)
    clear = 0.1 + 0.05 * rng.random((6, 64, 64)).astype(np.float32)
    P = np.zeros((64, 64), np.float32); P[20:40, 20:40] = 1.0
    x = clear * (1 - 0.5 * P[None])                      # every band loses half its light in the shadow
    out, r = ratio_baseline(x, P, np.ones((64, 64), bool))
    assert np.allclose(r, 2.0, atol=0.15)
    assert np.array_equal(out[:, P == 0], x[:, P == 0])  # far-lit pixels untouched
