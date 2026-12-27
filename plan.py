"""The experiment plan and the decision rules, written down before the full run."""
from experiment import Cell

MAIN_OPTS = ["adamw", "muon", "norm_only", "graphmuon"]
DEPTHS = [2, 8, 16]
DEEP = 16

MAIN = [Cell(model=m, init=i, opt=o, depth=d) for d in [2, 16, 8] for m in ("gcn", "mlp") for i in ("glorot", "he") for o in MAIN_OPTS]
CONTROLS = (
    [Cell(model=m, init=i, opt=o, depth=DEEP) for o in ("norm_shared", "input_rms", "metric_only") for m in ("gcn", "mlp") for i in ("glorot", "he")]
    + [Cell(init=i, opt=o, depth=DEEP) for o in ("norm_pre", "norm_eps1e-5", "norm_eps1e-8") for i in ("glorot", "he")]
    + [Cell(model=m, opt="adamw_eps8", depth=DEEP) for m in ("gcn", "mlp")]
    + [Cell(opt=o, depth=DEEP, bias=True) for o in ("adamw", "muon", "norm_only")]
    + [Cell(init=i, opt=o, depth=DEEP, residual=True) for i in ("glorot", "he") for o in MAIN_OPTS])

# Every contrast is a sum of signed cells, computed per seed: (sign, model, init, optimiser, depth)
def _gap(a, b, model, init, depth, sign=1):
    return [(sign, model, init, a, depth), (-sign, model, init, b, depth)]

CONTRASTS = {
    "H1": ("Step normalisation helps more at depth 16 than at depth 2 (GCN, Glorot)",
           _gap("norm_only", "muon", "gcn", "glorot", DEEP) + _gap("norm_only", "muon", "gcn", "glorot", 2, -1), 5.0),
    "H2": ("At depth 16 it helps more under Glorot than under He (GCN)",
           _gap("norm_only", "muon", "gcn", "glorot", DEEP) + _gap("norm_only", "muon", "gcn", "he", DEEP, -1), 0.0),
    "H3": ("H1 also holds with no graph (MLP, Glorot)",
           _gap("norm_only", "muon", "mlp", "glorot", DEEP) + _gap("norm_only", "muon", "mlp", "glorot", 2, -1), 0.0),
    "H4": ("Normalisation helps more than the graph metric (GCN, Glorot, depth 16)",
           _gap("norm_only", "metric_only", "gcn", "glorot", DEEP), 0.0),
    "H5": ("Letting s differ between layers helps, compared with one shared s (GCN, Glorot, depth 16)",
           _gap("norm_only", "norm_shared", "gcn", "glorot", DEEP), 0.0),
    "H6": ("Measuring s after graph propagation beats measuring it before (GCN, Glorot, depth 16)",
           _gap("norm_only", "norm_pre", "gcn", "glorot", DEEP), 0.0),
    "H7": ("Removing the published floor on s helps (GCN, Glorot, depth 16)",
           _gap("norm_only", "norm_eps1e-5", "gcn", "glorot", DEEP), 0.0),
}
