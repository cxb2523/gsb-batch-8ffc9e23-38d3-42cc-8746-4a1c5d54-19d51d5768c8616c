"""shape / view-dependence regularisers for the E7 curve trainer (imported by e7_curves_train.py only when a
P61 switch is set; every switch defaults to off = unchanged trainer). Shape helpers follow an earlier
experiment of ours, re-implemented for the current trainer.

  E7_P61_ANISO=r    volume-preserving cap of max(sigma)/min(sigma) at r (projection after every optimiser step: the
                    log-scales of a splat knot are contracted around their mean, the product of the sigmas stays)
  E7_P61_SMIN=k     sigma floor k x pixel footprint z/f of the best TRAIN camera (needles with sigma ~ 1e-7 get a
                    pixel-sized thickness, so a small rotation error no longer turns them into spikes)
  E7_P61_ERANK=w    effective-rank penalty (Hyung et al. 2024, arXiv 2406.11672): max(-log(erank - 1 + 1e-5), 0),
                    > 0 only for erank < 2 (rank-1 needles); discs and blobs are free
  E7_P61_SHREG=w    L2 on the higher SH bands, band l weighted l^2 (w x mean over rows of sum_l l^2 |c_l|^2 / 15):
                    damps view-dependent colour that only a few train cameras constrain (off-trajectory colour shifts)
"""
import math

import torch


def cam_centres(VM):
    R = VM[:, :3, :3]; t = VM[:, :3, 3]
    return -(R.transpose(1, 2) @ t[..., None])[..., 0]


@torch.no_grad()
def footprint(means, VM, K, W, H, near=None, chunk=200000):
    """[N] min over cameras whose frustum holds the point (z > near, inside the image) of z / f; points in no frustum:
    min over cameras of distance / f."""
    out = torch.empty(means.shape[0], device=means.device)
    fx = K[:, 0, 0]
    C = cam_centres(VM)
    nr = near if near is not None else torch.zeros(VM.shape[0], device=means.device)
    for a in range(0, means.shape[0], chunk):
        m = means[a:a + chunk]
        Xc = torch.einsum('cij,nj->cni', VM[:, :3, :3], m) + VM[:, None, :3, 3]
        z = Xc[..., 2]; zc = z.clamp_min(1e-6)
        u = K[:, None, 0, 0] * Xc[..., 0] / zc + K[:, None, 0, 2]
        v = K[:, None, 1, 1] * Xc[..., 1] / zc + K[:, None, 1, 2]
        inside = (z > nr[:, None]) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        r = z / fx[:, None]
        best = torch.where(inside, r, torch.full_like(r, float('inf'))).amin(0)
        fb = ((m[None] - C[:, None]).norm(dim=-1).clamp_min(1e-6) / fx[:, None]).amin(0)
        out[a:a + chunk] = torch.where(torch.isfinite(best), best, fb)
    return out


@torch.no_grad()
def project_scales(S, fp, aniso=0.0, smin=0.0):
    """S: log-scales [N, K, 3] (or [N, 3]) modified in place; fp [N] footprint (only for smin). Returns #rows changed."""
    shp = S.shape
    L = S.reshape(shp[0], -1, 3)
    changed = torch.zeros(shp[0], dtype=torch.bool, device=S.device)
    if aniso > 0:
        lr = math.log(aniso)
        m = L.mean(-1, keepdim=True)
        spread = L.amax(-1, keepdim=True) - L.amin(-1, keepdim=True)
        f = torch.where(spread > lr, lr / spread.clamp_min(1e-12), torch.ones_like(spread))
        changed |= (f < 1).reshape(shp[0], -1).any(1)
        L.copy_(m + (L - m) * f)
    if smin > 0:
        lo = torch.log((smin * fp).clamp_min(1e-12))[:, None, None]
        changed |= (L < lo).reshape(shp[0], -1).any(1)
        L.copy_(torch.maximum(L, lo))
    S.copy_(L.reshape(shp))
    return int(changed.sum())


def erank_loss(s):
    v = torch.exp(2 * s.reshape(-1, 3).float())
    p = v / v.sum(-1, keepdim=True).clamp_min(1e-30)
    er = torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum(-1))
    return torch.clamp(-torch.log(er - 1 + 1e-5), min=0).mean()


_BAND_W = None


def sh_band_loss(shN):
    """shN [N, 15, 3] (bands 1..3: 3 + 5 + 7 coefficients) -> mean over rows of sum_l l^2 |c_l|^2 / 15."""
    global _BAND_W
    if _BAND_W is None or _BAND_W.device != shN.device:
        _BAND_W = torch.tensor([1.0] * 3 + [4.0] * 5 + [9.0] * 7, device=shN.device)
    n = shN.shape[1]
    return ((shN.float() ** 2).sum(-1) * _BAND_W[:n]).sum(-1).mean() / n
