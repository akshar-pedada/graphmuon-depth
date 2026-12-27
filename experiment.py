"""Data, model, a trainer that runs all replicas of a cell in one batch, and a resumable runner."""
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace  # noqa: F401  (replace is used by the notebook)

import pandas as pd
import torch
import torch.nn.functional as F

from graphmuon import AdamW, GraphMuon, fro, rms_output_change

GAMMA = 0.3
OPTIMISERS = {  # name: (gamma, scale rule, scale_eps)
    "adamw": None, "adamw_eps8": None,
    "muon": (0.0, "none", 0.0),
    "graphmuon": (GAMMA, "output", 1e-5),    # as published
    "norm_only": (0.0, "output", 0.0),       # its step normalisation alone, without the floor
    "norm_eps1e-5": (0.0, "output", 1e-5),   # the same with the paper's floor
    "norm_eps1e-8": (0.0, "output", 1e-8),   # the same with the floor of the authors' code
    "metric_only": (GAMMA, "none", 0.0),     # its graph metric alone
    "norm_pre": (0.0, "pre", 0.0), "input_rms": (0.0, "input_rms", 0.0), "norm_shared": (0.0, "shared", 0.0),
}
HALF_DECADES = [1.0, 3.0]


def grid(lo, hi):
    """1, 3, 10, 30, ... between 10^lo and 10^hi inclusive."""
    g = [round(m * 10.0 ** e, 12) for e in range(lo, hi + 1) for m in HALF_DECADES]
    return [v for v in g if v <= 10.0 ** hi * 1.0001]


def lr_grid(opt):
    """Seven rates each. Ranges differ because dividing by s (often about 0.01) enlarges the step."""
    if opt.startswith("adamw"):
        return grid(-4, -1)
    return grid(-3, 0) if OPTIMISERS[opt][1] == "none" else grid(-5, -2)


@dataclass(frozen=True)
class Cell:
    model: str = "gcn"       # gcn | mlp
    init: str = "glorot"     # glorot | he
    opt: str = "graphmuon"
    depth: int = 16
    bias: bool = False
    residual: bool = False
    width: int = 64
    epochs: int = 200


# ---------------------------------------------------------------- data

def load_planetoid(name, device, root="data"):
    if not hasattr(torch.jit, "script"):  # PyTorch 2.16 removed this; PyTorch Geometric still expects it
        torch.jit.script = lambda f, *a, **k: f
    from torch_geometric.datasets import Planetoid
    d = Planetoid(root, name)[0]
    n = d.num_nodes
    x = d.x / d.x.sum(1, keepdim=True).clamp(min=1)
    ei = torch.cat([d.edge_index, torch.arange(n).repeat(2, 1)], 1)
    deg = torch.bincount(ei[1], minlength=n).float()
    S = torch.sparse_coo_tensor(ei, (deg[ei[0]] * deg[ei[1]]).rsqrt(), (n, n)).coalesce()
    return dict(name=name, x=x.to(device), y=d.y.to(device), S=S.to(device), classes=int(d.y.max()) + 1)


def split(y, seed, per_class=20, n_val=500, n_test=1000):
    """The usual Planetoid sizes, redrawn for every seed so that results cover variation between splits."""
    g = torch.Generator().manual_seed(9000 + seed)
    y = y.cpu()
    perm = torch.randperm(len(y), generator=g)
    train = torch.cat([perm[y[perm] == c][:per_class] for c in range(int(y.max()) + 1)])
    rest = perm[~torch.isin(perm, train)]
    return train, rest[:n_val], rest[n_val:n_val + n_test]


# ---------------------------------------------------------------- model

def propagate(S, H):
    """S @ H for H of shape (..., n, d)."""
    shape = H.shape
    flat = H.reshape(-1, shape[-2], shape[-1]).permute(1, 0, 2).reshape(shape[-2], -1)
    return (S @ flat).reshape(shape[-2], -1, shape[-1]).permute(1, 0, 2).reshape(shape)


def initial_weights(cell, d_in, classes, seeds, n_lr, device):
    """A seed gives the same random draw for every optimiser, rate and initialisation, so comparisons are paired."""
    dims = [d_in] + [cell.width] * (cell.depth - 1) + [classes]
    gens = [torch.Generator().manual_seed(1000 + s) for s in seeds]
    W = []
    for a, b in zip(dims, dims[1:]):
        std = math.sqrt(2 / (a + b)) if cell.init == "glorot" else math.sqrt(2 / a)
        w = torch.stack([torch.randn(a, b, generator=g) for g in gens]) * std
        W.append(w[:, None].expand(-1, n_lr, -1, -1).clone().to(device).requires_grad_())
    bias = [torch.zeros(len(seeds), n_lr, 1, b, device=device, requires_grad=True) for b in dims[1:]] if cell.bias else []
    return W, bias


def forward(cell, data, W, bias, masks=None):
    """Returns logits, the matrix each weight multiplied, and the same matrix before graph propagation."""
    h = data["x"][None, None] if masks is None else data["x"][None, None] * masks[0]
    inputs, pre = [], []
    for l, w in enumerate(W):
        last = l == len(W) - 1
        if last and masks is not None:
            h = h * masks[1]
        inp = propagate(data["S"], h) if cell.model == "gcn" else h
        pre.append(h)
        inputs.append(inp)
        z = inp @ w
        if bias:
            z = z + bias[l]
        if last:
            return z, inputs, pre
        z = F.relu(z)
        h = z + h if cell.residual and z.shape == h.shape else z


# ---------------------------------------------------------------- training

def make_optimiser(name, W, lr):
    if name == "adamw":       # eps far below the gradients of a deep Glorot network
        return AdamW(W, lr, eps=1e-16)
    if name == "adamw_eps8":  # the library default
        return AdamW(W, lr, eps=1e-8)
    gamma, scale, scale_eps = OPTIMISERS[name]
    return GraphMuon(W, lr, gamma, scale, scale_eps=scale_eps)


def gather_mean(v, idx):
    """v: (R, L, n), idx: (R, k) node indices that differ by seed."""
    return v.gather(-1, idx[:, None].expand(-1, v.shape[1], -1)).mean(-1)


def train_cell(cell, data, lrs, seeds, drop=0.5, trace_at=()):
    """Train len(seeds) x len(lrs) replicas together. Returns one row per replica, and layer measurements."""
    device, (n, d), y = data["x"].device, data["x"].shape, data["y"]
    t0, R, L = time.time(), len(seeds), len(lrs)
    parts = [split(y, s) for s in seeds]
    idx = {k: torch.stack([p[i] for p in parts]).to(device) for i, k in enumerate(("train", "val", "test"))}
    lr = torch.tensor(lrs, device=device)[None, :, None, None]
    W, bias = initial_weights(cell, d, data["classes"], seeds, L, device)
    opt = make_optimiser(cell.opt, W, lr)
    opt_b = AdamW(bias, lr, wd=0.0, eps=1e-16)
    gens = [torch.Generator(device=device).manual_seed(5000 + s) for s in seeds]
    target = y.expand(R, L, n)

    def node_loss(out):
        return F.cross_entropy(out.flatten(0, 2), target.flatten(), reduction="none").view(R, L, n)

    def mask(shape):
        return torch.stack([(torch.rand(shape, generator=g, device=device) >= drop) for g in gens])[:, None] / (1 - drop)

    best = {k: torch.full((R, L), -1.0, device=device) for k in ("val", "test", "train", "epoch")}
    alive = torch.ones(R, L, dtype=torch.bool, device=device)
    died = torch.full((R, L), -1, device=device)
    curve, trace = [], []
    for ep in range(cell.epochs):
        out, inputs, pre = forward(cell, data, W, bias, (mask((n, d)), mask((n, cell.width))))
        loss = gather_mean(node_loss(out), idx["train"])
        for p in W + bias:
            p.grad = None
        torch.where(alive, loss, 0.0).sum().backward()
        with torch.no_grad():
            inputs, pre = [x.detach() for x in inputs], [x.detach() for x in pre]
            for p in W + bias:
                p.grad.nan_to_num_(0, 0, 0)
            old = [p.clone() for p in W] if ep in trace_at else None
            opt.step(inputs, pre)
            opt_b.step()
            if old is not None:
                trace.append(layer_stats(cell, data, ep, inputs, W, old, lrs, seeds))
            logits = forward(cell, data, W, bias)[0]
            ok = torch.isfinite(logits).flatten(2).all(-1) & torch.isfinite(loss)
            died[alive & ~ok] = ep
            alive &= ok
            for p in W + bias:  # a dead replica is set to zero and no longer counted
                p.nan_to_num_(0, 0, 0).mul_(alive[..., None, None])
            hit = (logits.argmax(-1) == y).float()
            acc = {k: gather_mean(hit, idx[k]) for k in idx}
            better = alive & (acc["val"] > best["val"])
            for k in acc:
                best[k] = torch.where(better, acc[k], best[k])
            best["epoch"] = torch.where(better, float(ep), best["epoch"])
            if ep + 1 in (10, 50, cell.epochs):
                curve.append((ep + 1, torch.where(alive, gather_mean(node_loss(logits), idx["train"]), torch.nan).tolist()))
    # a run that diverged at any point is scored as guessing, so instability cannot hide behind an early good epoch
    chance = 1 / data["classes"]
    dead = died >= 0
    cols = {k: (torch.where(dead, chance, v) if k != "epoch" else v).tolist() for k, v in best.items()}
    cols["diverged_at"] = died.tolist()
    sec = (time.time() - t0) / (R * L)
    rows = [dict(dataset=data["name"], **asdict(cell), seed=s, lr=l, seconds=sec, **{k: v[i][j] for k, v in cols.items()},
                 **{f"train_loss_{e}" if e != cell.epochs else "train_loss_end": v[i][j] for e, v in curve})
            for i, s in enumerate(seeds) for j, l in enumerate(lrs)]
    return rows, [r for t in trace for r in t]


@torch.no_grad()
def layer_stats(cell, data, ep, inputs, W, old, lrs, seeds):
    """Mechanism measurements for every layer of every replica."""
    R, L, out = len(seeds), len(lrs), []
    root = data["S"].to_dense().diagonal().rsqrt() if cell.model == "gcn" else torch.ones(len(data["y"]), device=W[0].device)
    u = (root / root.norm())[:, None]  # direction that repeated propagation converges to
    for l, (X, w, o) in enumerate(zip(inputs, W, old)):
        dW, XW = w - o, X @ o
        stats = dict(input_rms=fro(X) / math.sqrt(X.shape[-1] * X.shape[-2]), grad_rms=fro(w.grad) / math.sqrt(w[0, 0].numel()),
                     s=rms_output_change(X, dW), rel_step=fro(dW) / fro(o), rel_output_change=fro(X @ dW) / fro(XW),
                     node_varying=(fro(X - u @ (u.T @ X)) / fro(X)) ** 2)
        stats = {k: v.reshape(v.shape[0], v.shape[1]).expand(R, L).tolist() for k, v in stats.items()}
        out += [dict(dataset=data["name"], **asdict(cell), seed=s, lr=r, epoch=ep, layer=l, **{k: v[i][j] for k, v in stats.items()})
                for i, s in enumerate(seeds) for j, r in enumerate(lrs)]
    return out


# ---------------------------------------------------------------- resumable runner

class Lab:
    """Runs cells, tunes the learning rate of each, and saves every result so a lost session can continue."""

    def __init__(self, data, folder, tune_seeds, test_seeds, max_extend=3):
        self.data, self.folder, self.tune_seeds, self.test_seeds, self.max_extend = data, folder, tune_seeds, test_seeds, max_extend
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, f"runs_{data['name']}.jsonl")
        self.rows = [json.loads(x) for x in open(self.path)] if os.path.exists(self.path) else []

    def _have(self, cell, phase):
        want = dict(asdict(cell), phase=phase)
        return [r for r in self.rows if all(r[k] == v for k, v in want.items())]

    def _run(self, cell, lrs, seeds, phase):
        rows = [dict(r, phase=phase) for r in train_cell(cell, self.data, lrs, seeds)[0]]
        with open(self.path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        self.rows += rows

    def tune(self, cell):
        """Best mean validation accuracy on the tuning seeds. If the best rate is at an edge, the grid is extended."""
        def score():
            q = pd.DataFrame(self._have(cell, "tune"))
            return q.groupby("lr").val.mean()
        if not self._have(cell, "tune"):
            self._run(cell, lr_grid(cell.opt), self.tune_seeds, "tune")
        while True:
            m = score()
            lr, lrs = m.idxmax(), sorted(m.index)
            extended = len(lrs) - len(lr_grid(cell.opt))
            if lr not in (lrs[0], lrs[-1]) or extended >= 2 * self.max_extend:
                return lr
            step = [lr / 10, lr / 3.1623] if lr == lrs[0] else [lr * 3.1623, lr * 10]
            self._run(cell, [float(f"{v:.3g}") for v in step], self.tune_seeds, "tune")

    def run(self, cell):
        if not self._have(cell, "test"):
            self._run(cell, [self.tune(cell)], self.test_seeds, "test")
        return pd.DataFrame(self._have(cell, "test"))

    def frame(self, phase="test"):
        return pd.DataFrame([r for r in self.rows if r["phase"] == phase])
