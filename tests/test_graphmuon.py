"""Checks of the optimiser, the trainer and the scaling argument. Run with: python tests/test_graphmuon.py"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from experiment import Cell, forward, initial_weights, propagate, train_cell  # noqa: E402
from graphmuon import AdamW, GraphMuon, fro, metric_powers, newton_schulz, rms_output_change  # noqa: E402


def toy(n=800, d=40, classes=3, seed=0, dtype=torch.float32):
    """A small graph with two-thirds of its edges inside classes."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(classes, (n,), generator=g)
    p = torch.where(y[:, None] == y[None], 0.02, 0.005)
    A = torch.triu((torch.rand(n, n, generator=g) < p), 1)
    A = (A | A.T).to(dtype) + torch.eye(n, dtype=dtype)
    deg = A.sum(1)
    x = torch.nn.functional.one_hot(y, d).to(dtype) + torch.rand(n, d, generator=g, dtype=dtype)
    return dict(name="toy", x=x / x.sum(1, keepdim=True), y=y, S=(A / (deg[:, None] * deg[None]).sqrt()).to_sparse().coalesce(), classes=classes)


def test_newton_schulz_flattens_singular_values():
    for shape in [(64, 64), (64, 7), (100, 20)]:
        sv = torch.linalg.svdvals(newton_schulz(torch.randn(3, *shape, generator=torch.Generator().manual_seed(0))))
        assert sv.max() < 1.5 and sv.median() > 0.6


def test_step_does_not_depend_on_gradient_size():
    M = torch.randn(32, 16)
    assert torch.allclose(newton_schulz(M), newton_schulz(M * 1e-12), rtol=1e-3, atol=1e-5)


def test_theorem_1_output_change_is_controlled():
    X = torch.randn(500, 64).double() @ torch.diag(torch.logspace(0, -2, 64).double())
    for gamma in (0.0, 0.3):
        o = GraphMuon([torch.zeros(64, 32).double()], 0.1, gamma, "output")
        D = o.direction(X, torch.randn(64, 32).double())
        assert abs(rms_output_change(X, D / o.step_scale(X, X, D)).item() * fro(D / o.step_scale(X, X, D)).item() / fro(D).item() - 1) < 1e-6


def test_theorem_2_orthonormal_in_graph_metric():
    X, M = torch.randn(500, 64).double(), torch.randn(64, 32).double()
    up, down = metric_powers(X, 1.0)
    P, _, Q = torch.linalg.svd(up(M), full_matrices=False)
    D = down(P @ Q)
    C = X.T @ X / 500
    C = C / C.diagonal().mean() + 1e-5 * torch.eye(64).double()
    assert torch.allclose(D.T @ C @ D, torch.eye(32).double(), atol=1e-6)


def test_floor_on_the_scale():
    """With tiny inputs, s stops at sqrt(scale_eps) instead of following them down."""
    D, X = torch.randn(64, 32), 1e-6 * torch.randn(500, 64)
    s = GraphMuon([torch.zeros(64, 32)], 0.1, scale="output", scale_eps=1e-5).step_scale(X, X, D)
    assert abs(s.item() - math.sqrt(1e-5)) < 1e-6


def test_adamw_matches_pytorch():
    w0, g = torch.randn(5, 4).double(), [torch.randn(5, 4).double() for _ in range(5)]
    a, b = w0.clone().requires_grad_(), w0.clone().requires_grad_()
    mine, ref = AdamW([a], 0.01), torch.optim.AdamW([b], lr=0.01, weight_decay=5e-4)
    for gi in g:
        a.grad, b.grad = gi.clone(), gi.clone()
        mine.step()
        ref.step()
    assert torch.allclose(a, b, atol=1e-10)


def test_propagate_matches_dense():
    data = toy(50)
    H = torch.randn(2, 3, 50, 7)
    assert torch.allclose(propagate(data["S"], H), data["S"].to_dense() @ H, atol=1e-5)


def test_proposition_scale_ratio():
    """Without biases, s in layer l under Glorot is s under He times the product of the earlier std ratios."""
    data = toy(dtype=torch.float64)
    s = {}
    for init in ("glorot", "he"):
        W, _ = initial_weights(Cell(init=init, depth=12), 40, 3, [0], 1, "cpu")
        W = [w.detach().double().requires_grad_() for w in W]
        out, X, H = forward(Cell(depth=12), data, W, [])
        torch.nn.functional.cross_entropy(out[0, 0] * 0 + out[0, 0], data["y"]).backward()
        s[init] = torch.stack([rms_output_change(x, torch.ones_like(w)).squeeze() for x, w in zip(X, W)]).detach()
    first = math.sqrt(40 / (40 + 64))
    predicted = torch.tensor([1.0] + [first * 2 ** (-(l - 1) / 2) for l in range(1, 12)]).double()
    assert torch.allclose(s["glorot"] / s["he"], predicted, rtol=1e-5)


def test_replicas_are_independent():
    """A run alone equals the same run in a batch, even when its neighbour diverges."""
    data, cell = toy(), Cell(opt="graphmuon", depth=4, epochs=5)
    alone = train_cell(cell, data, [1e-3], [1])[0][0]
    batch = train_cell(cell, data, [1e-3, 1e12], [0, 1])[0]
    assert batch[3]["diverged_at"] >= 0 and abs(batch[3]["test"] - 1 / 3) < 1e-6
    assert abs(alone["train_loss_end"] - batch[2]["train_loss_end"]) < 1e-3


def test_every_optimiser_learns():
    data = toy()
    from experiment import OPTIMISERS, lr_grid
    for opt in OPTIMISERS:
        rows = train_cell(Cell(opt=opt, depth=2, epochs=25), data, lr_grid(opt), [0])[0]
        assert max(r["test"] for r in rows) > 0.6, (opt, rows)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed", name)
