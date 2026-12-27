"""Tables, decision rules and figures."""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plan import CONTRASTS, DEEP, DEPTHS, MAIN_OPTS

NAMES = dict(adamw="AdamW", adamw_eps8="AdamW (default eps)", muon="Muon", norm_only="Muon + normalised step", graphmuon="GraphMuon (published)",
             metric_only="Muon + graph metric", norm_pre="Normalised, before propagation", input_rms="Muon / input RMS", norm_shared="Normalised, one shared s",
             **{"norm_eps1e-5": "Normalised, paper's floor", "norm_eps1e-8": "Normalised, code's floor"})
COLOURS = dict(adamw="#257de0", muon="#f47230", norm_only="#00b894", graphmuon="#f2a600")
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
MARKER = dict(adamw="o", muon="s", norm_only="^", graphmuon="D")  # shape repeats the colour, for low-contrast hues
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": "#52514e",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "font.size": 9, "legend.frameon": False})
TITLES = {("gcn", "glorot"): "GCN, Glorot", ("gcn", "he"): "GCN, He", ("mlp", "glorot"): "MLP (no graph), Glorot", ("mlp", "he"): "MLP (no graph), He"}


def t_interval(d, level=0.95):
    d = np.asarray(d, float)
    half = stats.t.ppf(0.5 + level / 2, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else np.nan
    return d.mean(), d.mean() - half, d.mean() + half


def plain(test):
    return test[(~test.bias) & (~test.residual)]


def summary(test, metric="test", scale=100):
    q = plain(test).groupby(["model", "init", "opt", "depth"])[metric].agg(["mean", "std"]) * scale
    return q.apply(lambda r: f"{r['mean']:.1f} ± {r['std']:.1f}", axis=1).unstack("depth")


def per_seed(test, terms, metric="test"):
    total = 0
    for sign, model, init, opt, depth in terms:
        q = plain(test)
        q = q[(q.model == model) & (q.init == init) & (q.opt == opt) & (q.depth == depth)].set_index("seed")[metric]
        if q.empty:
            return None
        total = total + sign * q
    return total.dropna()


def verdicts(test, majority):
    """Apply the rules from plan.py. Nothing here is adjusted after seeing results.

    supported: the 95% interval lies above 0 and the mean is above the stated minimum
    opposite:  the 95% interval lies below 0
    unclear:   anything else
    uninformative: no method involved beats always guessing the commonest class by 10 points in some setting
    """
    rows = []
    for key, (claim, terms, minimum) in CONTRASTS.items():
        d = per_seed(test, terms)
        if d is None:
            rows.append(dict(id=key, claim=claim, verdict="not run"))
            continue
        mean, lo, hi = t_interval(100 * d)
        settings = {}
        for _, model, init, opt, depth in terms:
            settings.setdefault((model, init, depth), []).append(100 * per_seed(test, [(1, model, init, opt, depth)]).mean())
        working = all(max(v) >= 100 * majority + 10 for v in settings.values())
        v = "supported" if lo > 0 and mean > minimum else "opposite" if hi < 0 else "unclear"
        rows.append(dict(id=key, claim=claim, points=f"{mean:+.1f}", interval=f"[{lo:+.1f}, {hi:+.1f}]", verdict=v if working else "uninformative"))
    return pd.DataFrame(rows).set_index("id")


def contrast_table(test, a, b, metric="test"):
    rows = []
    for (model, init), title in TITLES.items():
        row = dict(setting=title)
        for depth in DEPTHS:
            d = per_seed(test, [(1, model, init, a, depth), (-1, model, init, b, depth)], metric)
            row[f"depth {depth}"] = "" if d is None else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*t_interval(100 * d))
        rows.append(row)
    return pd.DataFrame(rows).set_index("setting")


# ---------------------------------------------------------------- figures

def fig_depth(test, metric="test", scale=100, label="Test accuracy (%)", log=False):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, TITLES.items()):
        for k, opt in enumerate(MAIN_OPTS):
            q = plain(test)
            q = q[(q.model == key[0]) & (q.init == key[1]) & (q.opt == opt)]
            if q.empty:
                continue
            g = q.groupby("depth")[metric]
            x = np.array(sorted(q.depth.unique())) * 1.03 ** (k - 1.5)  # small offsets keep error bars apart
            ci = [t_interval(g.get_group(d))[2] - g.get_group(d).mean() for d in sorted(q.depth.unique())]
            ax.errorbar(x, scale * g.mean(), scale * np.nan_to_num(ci), color=COLOURS[opt], marker=MARKER[opt], ms=6, lw=2, elinewidth=1.2, label=NAMES[opt])
        ax.set_xscale("log", base=2)
        ax.set_xticks(DEPTHS, [str(d) for d in DEPTHS])
        ax.minorticks_off()
        if log:
            ax.set_yscale("log")
        ax.set_title(title, loc="left")
    fig.supxlabel("Depth (layers)", color="#52514e", fontsize=9)
    fig.supylabel(label, color="#52514e", fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return fig


def fig_contrasts(test):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (key, (claim, terms, _)) in enumerate(CONTRASTS.items()):
        d = per_seed(test, terms)
        if d is None:
            continue
        mean, lo, hi = t_interval(100 * d)
        ax.plot([lo, hi], [i, i], color=COLOURS["adamw"], lw=2)
        ax.plot(mean, i, "o", color=COLOURS["adamw"], ms=8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(CONTRASTS)), [f"{k}: {c[0]}" for k, c in CONTRASTS.items()], fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in test accuracy (points, 95% interval)")
    fig.tight_layout()
    return fig


def fig_scale_theory(trace, first_ratio):
    """At initialisation: s in each layer, and the Glorot/He ratio of layer inputs against the prediction."""
    q = trace[(trace.epoch == 0) & (trace.opt == "norm_only")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for model, colour in (("gcn", COLOURS["adamw"]), ("mlp", COLOURS["muon"])):
        s = q[q.model == model].groupby(["init", "layer"]).s.median()
        for init, ls in (("he", "-"), ("glorot", "--")):
            axes[0].semilogy(s[init], ls, color=colour, lw=2, label=f"{model.upper()}, {'He' if init == 'he' else 'Glorot'}")
        r = q[q.model == model].pivot_table(index=["seed", "layer"], columns="init", values="input_rms")
        r = (r.glorot / r.he).groupby("layer").mean()
        axes[1].semilogy(r, "o", color=colour, ms=6 if model == "gcn" else 3, label=f"{model.upper()}, measured")
    layers = np.arange(1, int(q.layer.max()) + 1)
    axes[1].semilogy(layers, first_ratio * 2.0 ** (-(layers - 1) / 2), color=MUTED, lw=1.2, label="Predicted")
    for eps, name in ((1e-5, "floor in the paper"), (1e-8, "floor in the code")):
        axes[0].axhline(math.sqrt(eps), color=MUTED, lw=1, ls=":")
        axes[0].text(15, math.sqrt(eps) * 1.1, name, fontsize=7.5, color=MUTED, ha="right")
    axes[0].set_title("Step scale s, before any floor", loc="left")
    axes[1].set_title("Layer input size, Glorot divided by He", loc="left")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 5)
    axes[0].legend(fontsize=8, ncol=2, loc="upper center")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Layer")
    fig.tight_layout()
    return fig


def fig_mechanism(trace, model="gcn", epochs=(0, 10, 50)):
    """How far each update moves each layer's output, relative to the output itself."""
    opts = ["adamw", "muon", "norm_only"]
    fig, axes = plt.subplots(2, len(epochs), figsize=(9, 5.4), sharex=True, sharey=True)
    for row, init in zip(axes, ("glorot", "he")):
        for ax, ep in zip(row, epochs):
            for opt in opts:
                q = trace[(trace.model == model) & (trace.init == init) & (trace.opt == opt) & (trace.epoch == ep)]
                ax.semilogy(q.groupby("layer").rel_output_change.median(), color=COLOURS[opt], marker=MARKER[opt], ms=5, lw=2, label=NAMES[opt])
            ax.set_title(f"{'Glorot' if init == 'glorot' else 'He'}, step {ep + 1}", loc="left")
    fig.supxlabel("Layer", color="#52514e", fontsize=9)
    fig.supylabel("Relative change in layer output", color="#52514e", fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return fig


def fig_lr(tune, model="gcn", depth=DEEP):
    """Tuning curves: is any optimiser winning only because its grid was better placed?"""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, init in zip(axes, ("glorot", "he")):
        for opt in MAIN_OPTS:
            q = plain(tune)
            q = q[(q.model == model) & (q.init == init) & (q.opt == opt) & (q.depth == depth)]
            ax.semilogx(100 * q.groupby("lr").val.mean(), "-", marker=MARKER[opt], color=COLOURS[opt], lw=2, ms=6, label=NAMES[opt])
        ax.set_title(TITLES[(model, init)] + f", depth {depth}", loc="left")
        ax.set_xlabel("Learning rate")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig
