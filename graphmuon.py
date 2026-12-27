"""AdamW, Muon and GraphMuon for many independent replicas at once.

Every weight has shape (..., d_in, d_out); all leading dimensions are independent replicas
(seeds, learning rates, layers). Nothing mixes information across replicas.

GraphMuon follows Hadad et al., arXiv 2611.08379, Algorithm 1 and Appendix G.3.
"""
import math
import torch

NS = (3.4445, -4.7750, 2.0315)


def fro(M):
    return torch.linalg.matrix_norm(M, keepdim=True)


def newton_schulz(M, steps=5, eps=1e-30):
    """Push the singular values of M towards 1.

    The usual eps of 1e-7 is not negligible here: gradients in a deep Glorot network can be smaller than that,
    and the update would then shrink for a numerical reason instead of the one under study.
    """
    a, b, c = NS
    X = M / (fro(M) + eps)
    flip = X.shape[-2] > X.shape[-1]
    if flip:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        AX = A @ X
        X = a * X + b * AX + c * (A @ AX)
    return X.mT if flip else X


def safe_eigh(C):
    """Batched eigh. Replicas that have already blown up get the identity so they cannot crash the rest."""
    bad = ~torch.isfinite(C).flatten(-2).all(-1)
    if bad.any():
        C = torch.where(bad[..., None, None], torch.eye(C.shape[-1], device=C.device, dtype=C.dtype), C)
    try:
        return torch.linalg.eigh(C)
    except torch.linalg.LinAlgError:
        lam, V = torch.linalg.eigh(C.double().cpu())
        return lam.to(C), V.to(C)


def metric_powers(X, gamma, eps=1e-5, max_full=512):
    """Functions applying Cbar^{+gamma/2} and Cbar^{-gamma/2}, with C = X'X/n scaled to unit mean diagonal."""
    n, d = X.shape[-2:]
    diag = X.pow(2).sum(-2) / n
    mean = diag.mean(-1, keepdim=True) + 1e-30
    if d > max_full:  # diagonal approximation, as in the paper
        v = (diag / mean + eps)[..., None]
        return (lambda M: v ** (gamma / 2) * M), (lambda M: v ** (-gamma / 2) * M)
    C = X.mT @ X / n / mean[..., None] + eps * torch.eye(d, device=X.device, dtype=X.dtype)
    lam, V = safe_eigh(C)
    lam = lam.clamp(min=eps)[..., None]
    return (lambda M: V @ (lam ** (gamma / 2) * (V.mT @ M))), (lambda M: V @ (lam ** (-gamma / 2) * (V.mT @ M)))


def rms_output_change(X, D):
    """||X D||_F / (sqrt(n) ||D||_F): how much a unit-size update moves the layer output."""
    return fro(X @ D) / math.sqrt(X.shape[-2]) / fro(D).clamp(min=1e-30)


class AdamW:
    def __init__(self, params, lr, wd=5e-4, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.wd, self.betas, self.eps = params, lr, wd, betas, eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = 0

    @torch.no_grad()
    def step(self, inputs=None, pre_inputs=None):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.params, self.m, self.v):
            m.mul_(b1).add_(p.grad, alpha=1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            U = self.lr * (m / (1 - b1 ** self.t)) / ((v / (1 - b2 ** self.t)).sqrt() + self.eps)
            p.mul_(1 - self.lr * self.wd).sub_(U)


class GraphMuon:
    """Muon with an optional graph metric (gamma > 0) and an optional division of the step by a scale s.

    scale: none       plain Muon
           output     GraphMuon's rule, s = ||X D|| / (sqrt(n) ||D||), X = the matrix the weight multiplies
           pre        the same rule measured before graph propagation, so it cannot see the graph
           input_rms  RMS of the entries of X, ignoring the direction D (the rule of Polly, arXiv 2609.26811)
           shared     output rule, but every layer after the first uses the geometric mean over those layers

    scale_eps sits inside the square root, s = sqrt(s_raw^2 + scale_eps), as in the paper (1e-5) and in the
    authors' code (1e-8). It is a floor: s can never fall below sqrt(scale_eps), 0.0032 for the paper's value.
    0 gives the rule that the paper's Theorem 1 describes.
    """

    def __init__(self, params, lr, gamma=0.0, scale="none", momentum=0.95, wd=5e-4, eps=1e-5, scale_eps=0.0):
        self.scale_eps = scale_eps
        self.params, self.lr, self.gamma, self.scale = params, lr, gamma, scale
        self.mu, self.wd, self.eps = momentum, wd, eps
        self.buf = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def direction(self, X, M):
        if self.gamma == 0:
            return newton_schulz(M)
        up, down = metric_powers(X, self.gamma, self.eps)
        return down(newton_schulz(up(M)))

    @torch.no_grad()
    def step_scale(self, X, X_pre, D):
        if self.scale == "none":
            return torch.ones_like(fro(D))
        if self.scale == "input_rms":
            raw = (fro(X) / math.sqrt(X.shape[-2] * X.shape[-1])).expand_as(fro(D))
        else:
            raw = rms_output_change(X_pre if self.scale == "pre" else X, D)
        return (raw.square() + self.scale_eps).sqrt().clamp(min=1e-18)  # the clamp only avoids 0/0

    @torch.no_grad()
    def step(self, inputs, pre_inputs=None):
        pre_inputs = pre_inputs or inputs
        dirs = []
        for p, B, X in zip(self.params, self.buf, inputs):
            B.mul_(self.mu).add_(p.grad)
            dirs.append(self.direction(X, p.grad + self.mu * B))
        self.scales = [self.step_scale(X, H, D) for X, H, D in zip(inputs, pre_inputs, dirs)]
        if self.scale == "shared" and len(dirs) > 2:
            mean = torch.stack(self.scales[1:]).log().mean(0).exp()
            self.scales[1:] = [mean] * (len(dirs) - 1)
        for p, D, s in zip(self.params, dirs, self.scales):
            r = math.sqrt(max(1, p.shape[-2] / p.shape[-1]))
            p.mul_(1 - self.lr * r * self.wd).sub_(self.lr * r * D / s)
