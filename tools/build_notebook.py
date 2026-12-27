"""Builds the self-contained Colab notebook from the modules, so the two cannot drift apart.

    python tools/build_notebook.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
cells = []


def md(text):
    cells.append(dict(cell_type="markdown", metadata={}, source=text.strip()))


def code(text):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip()))


def module(path):
    code(f"%%writefile {path}\n" + (ROOT / path).read_text(encoding="utf8"))


md(r"""
# Does graph-aware optimisation rescue deep GNNs, or repair their initialisation?

**GraphMuon** ([Hadad et al., NeurIPS 2026](https://arxiv.org/abs/2611.08379)) is a new optimiser for graph neural networks. It takes a Muon step and divides it by $s$, the amount that step would move the layer's output. Its GCN experiments use two layers by default.

This project asks what that rule does in **deep** networks, and whether any benefit comes from the graph.

**Motivation.** [Park et al. (2026)](https://arxiv.org/abs/2506.04653) argue that much of the failure of deep GNNs comes from Glorot initialisation combined with ReLU, which shrinks activations layer by layer, with or without a graph. Dividing by $s$ enlarges the step exactly where activations are small. So the rule might help deep GNNs simply by undoing a poor initialisation.

**Closest earlier work.** [Polly (2026)](https://arxiv.org/abs/2609.26811) scales Muon steps by input size in deep MLPs, with He initialisation, layer-local losses and no graph. [Alano's blog posts (2026)](https://brunoalano.com/writing/muon-optimizer-gnns/) compare plain Muon with AdamW on deep GCNs.

**Contents:** 1. The argument · 2. Code · 3. Tests · 4. Hypotheses · 5. The mechanism at the start of training · 6. Main experiment · 7. Verdicts · 8. Controls · 9. Mechanism during training · 10. Export
""")

md(r"""
## 1. The argument

Layer $l$ computes $H_{l+1}=\mathrm{ReLU}(X_lW_l)$ with $X_l=SH_l$ in a GCN and $X_l=H_l$ in an MLP. For an update direction $D$, GraphMuon's rule is

$$\Delta W_l=-\eta\,\frac{D}{s_l},\qquad s_l=\sqrt{\frac{\|X_lD\|_F^2}{n\,\|D\|_F^2}+\epsilon}.$$

**Proposition.** Take a network without biases, and draw Glorot and He weights from the same random numbers. With input width $a$ and hidden width $d$, for every $l\ge1$:

$$X_l^{\text{Glorot}}=\sqrt{\tfrac{a}{a+d}}\;2^{-(l-1)/2}\,X_l^{\text{He}} .$$

*Proof.* The weight standard deviations have ratio $\sqrt{a/(a+d)}$ in the first layer and $1/\sqrt2$ in every hidden layer. ReLU and multiplication by $S$ satisfy $f(cH)=c\,f(H)$ for $c>0$, so these constants pass straight through and multiply. ∎

**Consequences for a fixed direction $D$**
1. With $\epsilon=0$, $s_l$ carries the same factor. Glorot networks therefore take steps that grow by $\sqrt2$ per layer relative to He networks. The graph plays no part in this.
   Relative to the layer's output, a plain Muon step has the same effect at any input scale, because $X_lD$ and $X_lW_l$ shrink together. The normalised step does not: its relative effect grows as the output shrinks.
2. With $\epsilon>0$, $s_l$ cannot fall below $\sqrt\epsilon$. The paper uses $\epsilon=10^{-5}$, a floor of 0.0032. Once $s_l$ would fall below that, the rule turns back into plain Muon with a constant multiplier.

The proposition concerns initialisation only. What happens during training is an empirical question.
""")

md("## 2. Code\n\nThe cells below write four small modules. Every learning rate and seed of a setting trains together as one GPU batch.")
code("""%pip install -q torch_geometric
import os
os.makedirs("tests", exist_ok=True)""")
for m in ("graphmuon.py", "experiment.py", "plan.py", "analysis.py"):
    module(m)
md("## 3. Tests\n\nThese cover the paper's two theorems, the proposition above, agreement of AdamW with PyTorch, and independence of the replicas in a batch.")
module("tests/test_graphmuon.py")
code("!python -W ignore tests/test_graphmuon.py")

md(r"""
## 4. Hypotheses and rules

| | Claim | Contrast |
|---|---|---|
| **H1** | Step normalisation helps more at depth 16 than at depth 2 | (normalised − Muon) at 16 minus the same at 2; must exceed 5 points |
| **H2** | It helps more under Glorot than under He | the same gap, Glorot minus He |
| **H3** | H1 also holds without a graph | H1 in an MLP |
| **H4** | Normalisation matters more than the graph metric | normalised − metric only |
| **H5** | Differences in $s$ **between layers** matter, not just its overall size | normalised − one shared $s$ |
| **H6** | Seeing the graph matters | $s$ after propagation − $s$ before |
| **H7** | The published floor $\epsilon$ holds the method back at depth | no floor − paper's floor |

H1 and H2 are the primary hypotheses. H1, H2 and H3 all supported would mean the rule mostly repairs initialisation. H6 supported would favour graph awareness.

**Rules**
- *Supported*: the 95% interval lies above 0 (and the mean above 5 points for H1). *Opposite*: it lies below 0. *Unclear*: anything else.
- *Uninformative*: in some setting involved, no method beats always guessing the commonest class by 10 points.
- Ten test seeds, each with its own data split, initial weights and dropout. Intervals are paired by seed and use the t distribution.
- The learning rate is tuned for every setting on three separate seeds. If the best rate is at an edge of the grid, the grid is extended.
- A run that diverges at any point is scored as random guessing.
- The other five hypotheses are secondary. With seven intervals, one false alarm would not be surprising.

**What was seen beforehand.** Short single-seed pilot runs were used to debug the code. They led to four changes: biases removed, a smaller epsilon for AdamW, separate learning-rate ranges, and a corrected position for $\epsilon$ in $s$. H7 was added after comparing the floor with values of $s$ at initialisation. No full run had been made when these rules were written.
""")
code("""import time, itertools, torch, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from experiment import *
from plan import *
import analysis as A

DATASET = "Cora"        # then "CiteSeer" to check that the findings carry over
QUICK = os.environ.get("QUICK") == "1"   # tiny run that only checks the code
OUT = "results_quick" if QUICK else "results"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "- choose a GPU runtime before the full run")

data = load_planetoid(DATASET, device)
lab = Lab(data, OUT, tune_seeds=[100] if QUICK else [100, 101, 102], test_seeds=[0, 1] if QUICK else list(range(10)), max_extend=0 if QUICK else 3)
fix = (lambda c: replace(c, epochs=2)) if QUICK else (lambda c: c)
majority = float(torch.bincount(data["y"]).max() / len(data["y"]))
print(f"{DATASET}: {len(data['y'])} nodes, {data['classes']} classes, commonest class {majority:.1%}")""")

md("## 5. The mechanism at the start of training\n\nLeft: $s$ in each layer with no floor. Dotted lines mark the two published floors; below a line, that version of the rule stops adapting. Right: the proposition against measurement.")
code("""first = []
for model, init in itertools.product(("gcn", "mlp"), ("glorot", "he")):
    first += train_cell(Cell(model=model, init=init, opt="norm_only", depth=16, epochs=1), data, [1e-6], list(range(2 if QUICK else 10)), trace_at=(0,))[1]
first = pd.DataFrame(first)
a = data["x"].shape[1]
A.fig_scale_theory(first, (a / (a + 64)) ** 0.5); plt.show()""")

md("## 6. Main experiment\n\nFour optimisers × GCN or MLP × Glorot or He × three depths. The first cell estimates the time. Results are saved after every setting, so if the run is interrupted, run the cells again and it continues.")
code("""def seconds(cell, n_lr, n_seed, epochs=3):
    train_cell(replace(cell, epochs=1), data, [1e-4] * n_lr, list(range(n_seed)))          # warm-up
    t = time.time(); train_cell(replace(cell, epochs=epochs), data, [1e-4] * n_lr, list(range(n_seed)))
    return (time.time() - t) / epochs * cell.epochs

per_depth = {}
if not QUICK:
    for d in DEPTHS:
        c = Cell(depth=d)
        per_depth[d] = seconds(c, 7, 3) + seconds(c, 1, 10)
    hours = [sum(per_depth[c.depth] for c in cs) / 3600 for cs in (MAIN, CONTROLS)]
    print(f"Estimated time: main {hours[0]:.1f} h, controls {hours[1]:.1f} h (more if grids need extending)")
    if device == "cuda": print(f"Peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")""")
code("""def run_all(cells):
    start = time.time()
    for k, c in enumerate(cells, 1):
        r = lab.run(fix(c)); flags = " bias" * c.bias + " residual" * c.residual
        print(f"[{k}/{len(cells)}, {(time.time() - start) / 60:.0f} min] {c.model} {c.init} depth {c.depth} {c.opt}{flags}: "
              f"test {100 * r.test.mean():.1f} ± {100 * r.test.std():.1f}, lr {r.lr.iloc[0]:g}, diverged {(r.diverged_at >= 0).sum()}/{len(r)}", flush=True)

run_all(MAIN)""")
code("""test = lab.frame("test")
A.fig_depth(test); plt.show()
print("Test accuracy (%), mean ± standard deviation"); display(A.summary(test))""")
md("Training loss shows whether the optimiser can fit the training nodes at all, which test accuracy can hide. Runs that diverged are left out of this figure; the counts are printed above.")
code("""A.fig_depth(test, "train_loss_end", 1, "Training loss after the last epoch", log=True); plt.show()
print("Normalised step minus Muon, test accuracy in points [95% interval]"); display(A.contrast_table(test, "norm_only", "muon"))
print("Published GraphMuon minus AdamW"); display(A.contrast_table(test, "graphmuon", "adamw"))""")
md("**Tuning curves.** A fair comparison needs each optimiser's peak to lie inside its range.")
code("""tune = lab.frame("tune")
A.fig_lr(tune); plt.show()""")

md("## 7. Controls and verdicts")
code("run_all(CONTROLS)")
code("""test = lab.frame("test")
table = A.verdicts(test, majority)
pd.set_option("display.max_colwidth", None); display(table)
A.fig_contrasts(test); plt.show()""")

md("""
## 8. Every variant at depth 16

- *Default epsilon*: is AdamW held back by a numerical constant?
- *Bias*: do the findings survive when bias terms are added back?
- *Residual*: the GraphMuon paper trains with residual connections. Do the differences remain?
""")
code("""q = test[test.depth == DEEP].copy()
q["variant"] = q.opt.map(A.NAMES) + q.bias.map({True: " (bias)", False: ""}) + q.residual.map({True: " (residual)", False: ""})
g = q.groupby(["model", "init", "variant"])
full = pd.DataFrame(dict(test=(100 * g.test.mean()).round(1), sd=(100 * g.test.std()).round(1), train_loss=g.train_loss_end.mean().round(3),
                         lr=g.lr.first(), diverged=g.diverged_at.apply(lambda d: int((d >= 0).sum()))))
display(full)""")

md("## 9. Mechanism during training\n\nEach update's effect on a layer's output, relative to the size of that output, at the tuned learning rate. \n\nWhat to expect at the first step: a Muon step is scaled by the layer input just as the output itself is, so its *relative* change should be about the same in every hidden layer. The normalised rule fixes the *absolute* change instead. Under Glorot the outputs shrink with depth, so its relative change should grow with depth.")
code("""trace = []
for init, opt in itertools.product(("glorot", "he"), ("adamw", "muon", "norm_only")):
    c = fix(Cell(init=init, opt=opt, depth=DEEP))
    trace += train_cell(replace(c, epochs=2 if QUICK else 51), data, [lab.tune(c)], list(range(2 if QUICK else 5)), trace_at=(0, 1, 2, 5, 10, 50))[1]
trace = pd.DataFrame(trace)
A.fig_mechanism(trace, epochs=(0, 1) if QUICK else (0, 10, 50)); plt.show()""")

md("""
## 10. Export

Packs the raw results into this notebook's output. Save the notebook afterwards, then run `python tools/extract_results.py` on your own computer to unpack them.
""")
code("""import base64, gzip, json
pack = dict(dataset=DATASET, quick=QUICK, device=device, majority=majority, runs=lab.rows, first=first.to_dict("records"), trace=trace.to_dict("records"))
blob = base64.b64encode(gzip.compress(json.dumps(pack).encode())).decode()
print("RESULTS_BEGIN" + blob + "RESULTS_END")""")

md("""
## Findings

See the [project README](README.md#findings).

**Limits**
- Small citation graphs. The GraphMuon paper's strongest results are on much larger OGB graphs.
- The paper's main claim is about training **speed**. This project measures accuracy and training loss at depth.
- The networks have no residual connections or biases in the main experiment, unlike the paper's.
- The metric strength is fixed at 0.3, while the paper tunes it.
- This is a re-implementation. Its update rule was checked against the authors' released code.
""")

for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
nb = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
    accelerator="GPU", colab=dict(name="graphmuon_depth.ipynb", provenance=[], gpuType="T4", toc_visible=True),
    kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")))
target = ROOT / "graphmuon_depth.ipynb"
if target.exists() and any(c.get("outputs") for c in json.loads(target.read_text(encoding="utf8"))["cells"]):
    raise SystemExit("The notebook holds saved outputs. Move or extract them first; nothing was changed.")
target.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf8")
print("wrote", target.name, len(cells), "cells")
