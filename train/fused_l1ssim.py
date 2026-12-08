"""(P62 stage 2) E7_FUSED_SSIM: the training loss 0.8 L1 + 0.2 (1 - SSIM) of e3_track.loss_fn as ONE Triton
forward kernel and ONE Triton backward kernel (own implementation; idea of a fused SSIM forward+backward as in
fused-ssim / Taming 3DGS, no code taken from there).

SSIM = e3_track.ssim: 11x11 Gaussian window (sigma 1.5), zero padding 5, per colour channel, C1 = 0.01^2, C2 = 0.03^2,
mean over all pixels and channels. Images are [B, H, W, 3] float32 (channel-last as gsplat renders them).

Kernel layout: one program per output tile of BH x BW pixels of one (image, channel). It loads the input tile with its
halo (IH x IW >= (BH + 10) x (BW + 10), powers of two, zeros outside the image = the zero padding) into registers and
blurs separably as two matrix products with banded Gaussian matrices (horizontal Z @ Gh, vertical Gv @ (Z @ Gh)),
exact fp32 (input_precision 'ieee', no TF32). Forward blurs the five maps x, y, xx, yy, xy, writes per tile the sums of
SSIM and |x - y| and the three partial-derivative maps dS/dmu_x, dS/d(E[x^2]), dS/d(E[xy]) of the SSIM map; backward
blurs these three maps again (the adjoint of a zero-padded symmetric blur is the same blur) and combines
    dL/dx = -w_ssim/N (G*Dm + 2 x G*Dxx + y G*Dxy) + w_l1/N sign(x - y).
Only x gets a gradient (y = ground truth). Without CUDA/Triton the caller keeps the reference loss (fused_available()).
"""
import math

import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:                                                                 # noqa: BLE001
    _HAVE_TRITON = False

BH, BW, IH, IW = 16, 32, 32, 64
C1, C2 = 0.01 ** 2, 0.03 ** 2
_G = [math.exp(-((i - 5.0) ** 2) / (2 * 1.5 ** 2)) for i in range(11)]
NORM = 1.0 / sum(_G)


def fused_available():
    return _HAVE_TRITON and torch.cuda.is_available()


if _HAVE_TRITON:
    @triton.jit
    def _gmats(NORMc, BH: tl.constexpr, BW: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr):
        jj = tl.arange(0, IW)
        jo = tl.arange(0, BW)
        dh = (jj[:, None] - jo[None, :]).to(tl.float32)                           # [IW, BW] input col - output col
        gh = tl.where((dh >= 0) & (dh <= 10), tl.exp(-(dh - 5.0) * (dh - 5.0) / 4.5) * NORMc, 0.0)
        ii = tl.arange(0, IH)
        io = tl.arange(0, BH)
        dv = (ii[None, :] - io[:, None]).to(tl.float32)                           # [BH, IH] input row - output row
        gv = tl.where((dv >= 0) & (dv <= 10), tl.exp(-(dv - 5.0) * (dv - 5.0) / 4.5) * NORMc, 0.0)
        return gh, gv

    @triton.jit
    def _blur(z, gh, gv):
        return tl.dot(gv, tl.dot(z, gh, input_precision='ieee'), input_precision='ieee')

    @triton.jit
    def _fwd_kernel(X, Y, D, PS, H, W, NORMc, C1c, C2c,
                    BH: tl.constexpr, BW: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr):
        pw = tl.program_id(0)
        ph = tl.program_id(1)
        pbc = tl.program_id(2)
        b = pbc // 3
        c = pbc % 3
        w0 = pw * BW
        h0 = ph * BH
        r = h0 - 5 + tl.arange(0, IH)
        q = w0 - 5 + tl.arange(0, IW)
        m = (r[:, None] >= 0) & (r[:, None] < H) & (q[None, :] >= 0) & (q[None, :] < W)
        off = ((b * H + r[:, None]) * W + q[None, :]).to(tl.int64) * 3 + c
        x = tl.load(X + off, mask=m, other=0.0)
        y = tl.load(Y + off, mask=m, other=0.0)
        gh, gv = _gmats(NORMc, BH, BW, IH, IW)
        mx = _blur(x, gh, gv)
        my = _blur(y, gh, gv)
        fxx = _blur(x * x, gh, gv)
        fyy = _blur(y * y, gh, gv)
        fxy = _blur(x * y, gh, gv)
        a1 = 2.0 * mx * my + C1c
        a2 = 2.0 * (fxy - mx * my) + C2c
        b1 = mx * mx + my * my + C1c
        b2 = (fxx - mx * mx) + (fyy - my * my) + C2c
        inv = 1.0 / (b1 * b2)
        s = a1 * a2 * inv
        dm = 2.0 * my * (a2 - a1) * inv - s * (2.0 * mx / b1 - 2.0 * mx / b2)
        dxx = -s / b2
        dxy = 2.0 * a1 * inv
        ro = h0 + tl.arange(0, BH)
        co = w0 + tl.arange(0, BW)
        mo = (ro[:, None] < H) & (co[None, :] < W)
        po = ro[:, None] * W + co[None, :]
        base = (pbc * 3).to(tl.int64) * H * W
        tl.store(D + base + po, dm, mask=mo)
        tl.store(D + base + H * W + po, dxx, mask=mo)
        tl.store(D + base + 2 * H * W + po, dxy, mask=mo)
        offc = ((b * H + ro[:, None]) * W + co[None, :]).to(tl.int64) * 3 + c
        xc = tl.load(X + offc, mask=mo, other=0.0)
        yc = tl.load(Y + offc, mask=mo, other=0.0)
        pid = (pbc * tl.num_programs(1) + ph) * tl.num_programs(0) + pw
        tl.store(PS + 2 * pid, tl.sum(tl.sum(tl.where(mo, s, 0.0), 1), 0))
        tl.store(PS + 2 * pid + 1, tl.sum(tl.sum(tl.abs(xc - yc), 1), 0))

    @triton.jit
    def _bwd_kernel(X, Y, D, GO, GX, H, W, NORMc, ks, kl,
                    BH: tl.constexpr, BW: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr):
        pw = tl.program_id(0)
        ph = tl.program_id(1)
        pbc = tl.program_id(2)
        b = pbc // 3
        c = pbc % 3
        w0 = pw * BW
        h0 = ph * BH
        r = h0 - 5 + tl.arange(0, IH)
        q = w0 - 5 + tl.arange(0, IW)
        m = (r[:, None] >= 0) & (r[:, None] < H) & (q[None, :] >= 0) & (q[None, :] < W)
        pi = r[:, None] * W + q[None, :]
        base = (pbc * 3).to(tl.int64) * H * W
        gh, gv = _gmats(NORMc, BH, BW, IH, IW)
        bm = _blur(tl.load(D + base + pi, mask=m, other=0.0), gh, gv)
        bxx = _blur(tl.load(D + base + H * W + pi, mask=m, other=0.0), gh, gv)
        bxy = _blur(tl.load(D + base + 2 * H * W + pi, mask=m, other=0.0), gh, gv)
        ro = h0 + tl.arange(0, BH)
        co = w0 + tl.arange(0, BW)
        mo = (ro[:, None] < H) & (co[None, :] < W)
        offc = ((b * H + ro[:, None]) * W + co[None, :]).to(tl.int64) * 3 + c
        xc = tl.load(X + offc, mask=mo, other=0.0)
        yc = tl.load(Y + offc, mask=mo, other=0.0)
        go = tl.load(GO)
        d = xc - yc
        sg = tl.where(d > 0, 1.0, tl.where(d < 0, -1.0, 0.0))
        g = go * (ks * (bm + 2.0 * xc * bxx + yc * bxy) + kl * sg)
        tl.store(GX + offc, g, mask=mo)


class _FusedL1SSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w_l1, w_ssim):
        x = x.detach().float().contiguous()
        y = y.detach().float().contiguous()
        B, H, W, C = x.shape
        assert C == 3 and y.shape == x.shape
        grid = (triton.cdiv(W, BW), triton.cdiv(H, BH), B * 3)
        D = torch.empty((B * 3, 3, H, W), device=x.device, dtype=torch.float32)
        PS = torch.empty((grid[0] * grid[1] * grid[2], 2), device=x.device, dtype=torch.float32)
        _fwd_kernel[grid](x, y, D, PS, H, W, NORM, C1, C2, BH=BH, BW=BW, IH=IH, IW=IW, num_warps=4)
        n = float(x.numel())
        s = PS.sum(0)
        ctx.save_for_backward(x, y, D)
        ctx.k = (-w_ssim / n, w_l1 / n)
        ctx.grid = grid
        return w_l1 * s[1] / n + w_ssim * (1.0 - s[0] / n)

    @staticmethod
    def backward(ctx, go):
        x, y, D = ctx.saved_tensors
        B, H, W, _ = x.shape
        gx = torch.empty_like(x)
        _bwd_kernel[ctx.grid](x, y, D, go.detach().float().contiguous().reshape(1), gx, H, W, NORM, ctx.k[0],
                              ctx.k[1], BH=BH, BW=BW, IH=IH, IW=IW, num_warps=4)
        return gx, None, None, None


def l1_ssim_loss(x, y, w_l1=0.8, w_ssim=0.2):
    """w_l1 * mean|x - y| + w_ssim * (1 - SSIM(x, y)) for x, y [B, H, W, 3] on CUDA; gradient only for x."""
    return _FusedL1SSIM.apply(x, y, float(w_l1), float(w_ssim))


def ssim_value(x, y):
    """mean SSIM only (tests): from the fused forward with w_l1 = 0, w_ssim = 1 (loss = 1 - SSIM)."""
    return 1.0 - l1_ssim_loss(x, y, 0.0, 1.0)
