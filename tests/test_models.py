import numpy as np
import pytest
import torch

from clearsky import config as C
from clearsky import models as M


def _inputs(B=2, H=64, W=64):
    torch.manual_seed(0)
    bands = torch.rand(B, 6, H, W)
    P = torch.zeros(B, 1, H, W)
    P[:, :, 20:36, 20:36] = 0.9
    aux = torch.zeros(B, 3, H, W)
    z = torch.randn(B, 6, H, W)
    z[:, C.SAR_MASK] = 1.0
    return torch.cat([bands, P, aux, z], 1), bands.clone()


@pytest.mark.parametrize("name", list(M.VERSIONS))
def test_shapes(name):
    inp, x = _inputs()
    out, aux = M.build(name, 8)(inp, x)
    assert out.shape == x.shape and aux.shape == x.shape and (out >= 0).all()


@pytest.mark.parametrize("name", ["geo", "geo_hybrid", "geo_sar", "geo_prior"])
def test_far_lit_guarantee_with_random_weights(name):
    inp, x = _inputs()
    m = M.build(name, 8)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
        out, _ = m(inp, x)
    far = torch.ones(64, 64, dtype=bool)
    far[20 - 8:36 + 8, 20 - 8:36 + 8] = False                       # gate = shadow dilated by 7 px
    assert torch.equal(out[:, :, far], x[:, :, far])


def test_hybrid_starts_as_physics():
    inp, x = _inputs()
    m = M.build("geo_hybrid", 8)
    out, L = m(inp, x)
    s_phy, L2 = m.physics(inp, x)
    assert torch.allclose(out, s_phy) and torch.allclose(L, L2)


def test_sar_mask_zero_means_sar_ignored():
    inp, x = _inputs()
    m = M.build("geo_sar", 8)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
        inp0 = inp.clone()
        inp0[:, M.N_IN:] = 0
        a = m(inp0, x)[0]
        for p in m.hyb.senc.parameters():
            p.add_(torch.randn_like(p))
        assert torch.allclose(a, m(inp0, x)[0])


def test_predict_any_size_and_roundtrip(tmp_path):
    m = M.build("geo_hybrid", 8)
    inp = np.random.rand(16, 50, 70).astype(np.float32)
    inp[6] = 0
    res = M.predict(m, inp, inp[:6].copy())
    assert res["out"].shape == (6, 50, 70)
    M.save(m, tmp_path / "m.pt", "geo_hybrid", 8, 1.0)
    m2, ck = M.load(tmp_path / "m.pt")
    assert ck["name"] == "geo_hybrid" and M.n_params(m2) == M.n_params(m)
