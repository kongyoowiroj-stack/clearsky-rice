"""Training loss of the PAWICH dissertation (Study 1):
P-weighted L1 + w_sam * SAM(core) + w_edge * SAM(edge) + w_ndvi * |NDVI error| (P > 0.05) + w_tv * TV(L, edge)."""
import torch

from . import config as C


def spectral_angle(a, b):
    cos = (a * b).sum(1, keepdim=True) / (a.norm(dim=1, keepdim=True) * b.norm(dim=1, keepdim=True) + 1e-6)
    return torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))


def ndvi_t(x):
    return (x[:, C.NIR] - x[:, C.RED]) / (x[:, C.NIR] + x[:, C.RED] + 1e-6)


def loss_fn(out, aux, tgt, valid, P, physics, lit_weight=0.1, w_sam=0.1, w_edge=0.05, w_ndvi=0.1, w_tv=0.05):
    n = out.shape[1]
    w = valid * (lit_weight + P)
    l1 = (w * (out - tgt).abs()).sum() / (w.sum() * n + 1e-8)
    ang = spectral_angle(out, tgt)
    core = (P >= C.CORE_P).float() * valid
    edge = ((P > C.EDGE_P) & (P < C.CORE_P)).float() * valid
    loss = l1 + w_sam * (ang * core).sum() / (core.sum() + 1e-6)
    loss = loss + w_edge * (ang * edge).sum() / (edge.sum() + 1e-6)
    sh = ((P > C.EDGE_P).float() * valid)[:, 0]
    loss = loss + w_ndvi * ((ndvi_t(out) - ndvi_t(tgt)).abs() * sh).sum() / (sh.sum() + 1e-6)
    if physics and w_tv > 0:
        dh = (aux[..., 1:, :] - aux[..., :-1, :]).abs() * edge[..., 1:, :]
        dw = (aux[..., :, 1:] - aux[..., :, :-1]).abs() * edge[..., :, 1:]
        loss = loss + w_tv * (dh.sum() + dw.sum()) / (edge.sum() * n + 1e-6)
    return loss
