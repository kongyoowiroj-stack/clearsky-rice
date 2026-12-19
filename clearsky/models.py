"""Model architectures (section 3.1). Every model is called as  out, aux = model(inp, x)
    inp : (B, 10 or 16, H, W)  [scaled bands (6), P, aux (3), (SAR block (6))]   H, W multiples of 16
    x   : (B, 6, H, W)         observed reflectance
    out : restored reflectance;  aux : illumination L (physics models) or the residual (DirectNet)

  name         version  what it is
  direct       v1       DirectNet: U-Net, free residual  out = x + 0.1 * UNet(inp)            (no physics)
  geo          v2       PAWICH-Geo-v3 physics: out = x / L + (1 - L) rho tanh(r), L = 1 - P_eff g(lambda)
  geo_hybrid   v3       geo + gated U-Net correction: out = S_phy + G * 0.1 * c                (PGNN hybrid)
  geo_sar      v4       geo_hybrid whose correction U-Net also reads Sentinel-1 through gated fusion
Outside the shadow gate G (and where P = 0) the physics models return x exactly (far-lit guarantee).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C

N_IN = C.N_BANDS + C.N_GEO


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), _gn(cout), nn.ReLU(inplace=True),
                               nn.Conv2d(cout, cout, 3, padding=1), _gn(cout), nn.ReLU(inplace=True))

    def forward(self, t):
        return self.f(t)


class UNet(nn.Module):
    """4-level U-Net (widths b, 2b, 4b, 8b; bottleneck 8b at 1/16). Optional SAR encoder joined at each
    level by gated fusion  F = F_o + m * sigmoid(W_g [F_o, F_s]) * W_s F_s  (W_s starts at zero)."""

    def __init__(self, cin, cout, base=32, sar_in=0):
        super().__init__()
        w = [base, 2 * base, 4 * base, 8 * base]
        self.enc = nn.ModuleList([Block(cin, w[0])] + [Block(w[i - 1], w[i]) for i in range(1, 4)])
        self.mid = Block(w[3], w[3])
        self.dec = nn.ModuleList([Block(2 * w[3], w[2]), Block(2 * w[2], w[1]), Block(2 * w[1], w[0]),
                                  Block(2 * w[0], w[0])])
        self.head = nn.Conv2d(w[0], cout, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.sar_in = sar_in
        if sar_in:
            ws = [max(8, base // 2), base, 2 * base, 4 * base]
            self.senc = nn.ModuleList([Block(sar_in, ws[0])] + [Block(ws[i - 1], ws[i]) for i in range(1, 4)])
            self.proj = nn.ModuleList([nn.Conv2d(ws[i], w[i], 1) for i in range(4)])
            self.gate = nn.ModuleList([nn.Conv2d(w[i] + ws[i], w[i], 1) for i in range(4)])
            for p in self.proj:
                nn.init.zeros_(p.weight)
                nn.init.zeros_(p.bias)

    def forward(self, t, z=None):
        skips, h = [], t
        hs, m = (z, z[:, C.SAR_MASK:C.SAR_MASK + 1]) if (self.sar_in and z is not None) else (None, None)
        for i in range(4):
            h = self.enc[i](h)
            if hs is not None:
                hs = self.senc[i](hs)
                h = h + m * torch.sigmoid(self.gate[i](torch.cat([h, hs], 1))) * self.proj[i](hs)
                hs, m = F.max_pool2d(hs, 2), F.avg_pool2d(m, 2)
            skips.append(h)
            h = F.max_pool2d(h, 2)
        h = self.mid(h)
        for i, s in enumerate(reversed(skips)):
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = self.dec[i](torch.cat([h, s], 1))
        return self.head(h)


class DirectNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.unet = UNet(N_IN, C.N_BANDS, base)

    def forward(self, inp, x):
        r = 0.1 * self.unet(inp[:, :N_IN])
        return (x + r).clamp(min=0.0), r


class PawichGeo(nn.Module):
    """Spectrally parameterized illumination (K = 2 basis functions over log-wavelength), refined shadow field
    within `dil` px of a detected shadow, gain bound gmax, smooth (low-resolution) coefficients, bounded light-up."""

    def __init__(self, base=32, K=2, gmax=0.85, dil=C.DIL, lowres=4, rho=0.1):
        super().__init__()
        n = C.N_BANDS
        self.n, self.K, self.gmax, self.dil, self.lowres, self.rho = n, K, gmax, dil, lowres, rho
        self.unet = UNet(N_IN, K + 1 + n, base)
        lam = torch.tensor(C.WAVELENGTHS_NM, dtype=torch.float32)
        t = torch.log(lam)
        t = (t - t.mean()) / t.std()
        self.basis = nn.Parameter(torch.stack([torch.ones(n), t], 1)[:, :K])
        self.bias = nn.Parameter(torch.zeros(n))

    def physics(self, inp, x):
        n, K = self.n, self.K
        P = inp[:, n:n + 1]
        y = self.unet(inp[:, :N_IN]).float()
        a = y[:, :K]
        if self.lowres > 1:
            a = F.interpolate(F.avg_pool2d(a, self.lowres), size=a.shape[-2:], mode="bilinear", align_corners=False)
        g = self.gmax * torch.sigmoid(torch.einsum("bkhw,nk->bnhw", a, self.basis) + self.bias[None, :, None, None])
        support = F.max_pool2d((P > 0.02).float(), 2 * self.dil + 1, stride=1, padding=self.dil)
        P_eff = (P + support * 0.5 * torch.tanh(y[:, K:K + 1])).clamp(0.0, 1.0)
        L = (1.0 - P_eff * g).clamp(min=1.0 - self.gmax)
        s_phy = x / L + (1.0 - L) * self.rho * torch.tanh(y[:, K + 1:K + 1 + n])
        return s_phy.clamp(min=0.0), L

    def forward(self, inp, x):
        return self.physics(inp, x)


class PawichGeoHybrid(PawichGeo):
    """Stage 2 U-Net sees [inp, clip(O/L), L] (+ SAR via gated fusion) and corrects only inside the gate G."""

    def __init__(self, base=32, use_sar=False, **kw):
        super().__init__(base, **kw)
        n = C.N_BANDS
        self.use_sar = use_sar
        self.hyb = UNet(N_IN + 2 * n, n, base, sar_in=C.N_SAR if use_sar else 0)

    def forward(self, inp, x, return_parts=False):
        n = self.n
        s_phy, L = self.physics(inp, x)
        P = inp[:, n:n + 1]
        G = F.max_pool2d((P > 0.02).float(), 2 * self.dil + 1, stride=1, padding=self.dil)
        xo = torch.cat([inp[:, :N_IN], (inp[:, :n] / L).clamp(0.0, 4.0), L], 1)
        z = inp[:, N_IN:N_IN + C.N_SAR] if (self.use_sar and inp.shape[1] >= N_IN + C.N_SAR) else None
        corr = G * 0.1 * self.hyb(xo, z).float()
        out = (s_phy + corr).clamp(min=0.0)
        if return_parts:
            return out, L, s_phy, corr
        return out, L


def ratio_prior(xs, P, cloud_dist, ring_px=10):
    """Non-ML baseline of section 1.3 inside the network, without gradients: per sample and band,
    r = median(lit ring around the shadow) / median(core shadow); prior = xs * (1 + (r - 1) * P).
    xs = x / scale (B, n, H, W), P (B, 1, H, W), cloud_dist (B, 1, H, W) with 0 on clouds."""
    with torch.no_grad():
        shadow = (P > C.EDGE_P).float()
        near = F.max_pool2d(shadow, 2 * ring_px + 1, stride=1, padding=ring_px)
        ring = (near > 0) & (shadow == 0) & (cloud_dist > 0)
        core = P >= C.CORE_P
        r = torch.ones(xs.shape[0], xs.shape[1], 1, 1, device=xs.device, dtype=xs.dtype)
        for b in range(xs.shape[0]):
            rb, cb = ring[b, 0], core[b, 0]
            if rb.sum() < 50:
                rb = (shadow[b, 0] == 0) & (cloud_dist[b, 0] > 0)
            if rb.sum() < 50 or cb.sum() < 20:
                continue
            lit = xs[b][:, rb].median(dim=1).values
            dark = xs[b][:, cb].median(dim=1).values.clamp(min=1e-4)
            r[b, :, 0, 0] = (lit / dark).clamp(1.0, 5.0)
        return (xs * (1 + (r - 1) * P)).clamp(0.0, 4.0)


class PawichGeoPrior(PawichGeoHybrid):
    """v5: v3 whose correction U-Net also sees the non-ML ratio prior (section 1.3, option 2) as 6 extra channels.
    Same physics gate, so far-lit pixels are still unchanged."""

    def __init__(self, base=32, **kw):
        super().__init__(base, use_sar=False, **kw)
        n = C.N_BANDS
        self.hyb = UNet(N_IN + 3 * n, n, base)

    def forward(self, inp, x, return_parts=False):
        n = self.n
        s_phy, L = self.physics(inp, x)
        P = inp[:, n:n + 1]
        G = F.max_pool2d((P > 0.02).float(), 2 * self.dil + 1, stride=1, padding=self.dil)
        prior = ratio_prior(inp[:, :n], P, inp[:, N_IN - 1:N_IN])
        xo = torch.cat([inp[:, :N_IN], (inp[:, :n] / L).clamp(0.0, 4.0), L, prior], 1)
        corr = G * 0.1 * self.hyb(xo, None).float()
        out = (s_phy + corr).clamp(min=0.0)
        if return_parts:
            return out, L, s_phy, corr
        return out, L


VERSIONS = {"direct": "v1 DirectNet", "geo": "v2 PAWICH-Geo (physics)",
            "geo_hybrid": "v3 PAWICH-Geo + hybrid", "geo_sar": "v4 PAWICH-Geo + hybrid + SAR",
            "geo_prior": "v5 PAWICH-Geo + hybrid + ratio prior"}
PHYSICS = {"geo", "geo_hybrid", "geo_sar", "geo_prior"}


def build(name, base=32):
    if name == "direct":
        return DirectNet(base)
    if name == "geo":
        return PawichGeo(base)
    if name == "geo_hybrid":
        return PawichGeoHybrid(base, use_sar=False)
    if name == "geo_sar":
        return PawichGeoHybrid(base, use_sar=True)
    if name == "geo_prior":
        return PawichGeoPrior(base)
    raise KeyError(f"unknown model {name}; choose from {list(VERSIONS)}")


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def save(model, path, name, base, scale, extra=None):
    torch.save({"name": name, "base": base, "scale": float(scale), "state": model.state_dict(),
                "n_params": n_params(model), **(extra or {})}, path)


class Ensemble(nn.Module):
    """Mean of several trained checkpoints of the same architecture (e.g. the 3 seeds of one config).
    Every member leaves far-lit pixels unchanged, so their mean does too (SPEC-2 holds by construction)."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, inp, x, return_parts=False):
        outs = [m(inp, x, return_parts=True) if return_parts else m(inp, x) for m in self.members]
        return tuple(torch.stack([o[i] for o in outs]).mean(0) for i in range(len(outs[0])))


def _load_one(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build(ck["name"], ck["base"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


def load(path, device="cpu"):
    """One checkpoint, or an ensemble when `path` is a list or a comma-separated string of checkpoints."""
    paths = list(path) if isinstance(path, (list, tuple)) else [q for q in str(path).split(",") if q.strip()]
    if len(paths) == 1:
        return _load_one(paths[0].strip(), device)
    loaded = [_load_one(q.strip(), device) for q in paths]
    cks = [ck for _, ck in loaded]
    if len({ck["name"] for ck in cks}) != 1 or len({float(ck["scale"]) for ck in cks}) != 1:
        raise ValueError("ensemble members must share architecture and input scale")
    ck = {k: v for k, v in cks[0].items() if k != "state"}
    ck.update({"version": f"{cks[0].get('version', cks[0]['name'])} | ensemble of {len(cks)}",
               "n_params": int(sum(int(c.get("n_params", 0)) for c in cks)), "ensemble": [q.strip() for q in paths],
               "mlflow_run_id": ",".join(str(c.get("mlflow_run_id", "")) for c in cks)})
    return Ensemble([m for m, _ in loaded]).to(device).eval(), ck


@torch.no_grad()
def predict(model, inp_np, x_np, device="cpu", parts=False):
    """Run on one chip of any size: pads to a multiple of 16, crops back. Returns numpy arrays."""
    from .data import pad16
    inp, (H, W) = pad16(inp_np)
    x, _ = pad16(x_np)
    ti = torch.from_numpy(np.ascontiguousarray(inp))[None].float().to(device)
    tx = torch.from_numpy(np.ascontiguousarray(x))[None].float().to(device)
    model.eval()
    hybrid = isinstance(model, PawichGeoHybrid) or (isinstance(model, Ensemble) and isinstance(model.members[0], PawichGeoHybrid))
    if parts and hybrid:
        out, L, s_phy, corr = model(ti, tx, return_parts=True)
    else:
        out, L = model(ti, tx)
        s_phy, corr = out, torch.zeros_like(out)
    f = lambda t: t[0, :, :H, :W].float().cpu().numpy()
    res = {"out": f(out), "aux": f(L)}
    if parts:
        res.update({"s_phy": f(s_phy), "corr": f(corr)})
    return res
