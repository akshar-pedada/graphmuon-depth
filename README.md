# Does graph-aware optimisation rescue deep GNNs, or repair their initialisation?

GraphMuon ([Hadad et al., NeurIPS 2026](https://arxiv.org/abs/2611.08379)) divides each Muon step by *s*, the amount the step would move a layer's output. Its GCN experiments use two layers by default. This project studies what the rule does in networks of up to 16 layers.

**The idea.** With Glorot initialisation and ReLU, activations shrink by √2 per layer, with or without a graph. Since *s* shrinks with them, the rule takes larger steps in deeper layers. It could therefore help deep GNNs by compensating for initialisation, not by using the graph. The constant ε inside *s* also sets a floor, and in a deep Glorot network most layers start below the published one.

**The test.** Four optimisers × GCN or MLP × Glorot or He × depth 2, 8 and 16, plus controls that remove one part of the rule at a time. Seven hypotheses and their decision rules are written in [`plan.py`](plan.py) and in the notebook. They were fixed before any full run.

## Results

Both datasets were run in full on a Colab T4 GPU, with the same plan and rules. CiteSeer was added as a replication after the Cora results were known.

GCN test accuracy (%), mean ± standard deviation over 10 seeds:

| Optimiser | Cora, 2 layers | Cora, 16, Glorot | Cora, 16, He | CiteSeer, 2 layers | CiteSeer, 16, Glorot | CiteSeer, 16, He |
|---|---|---|---|---|---|---|
| Muon | 79.1 ± 1.6 | 77.9 ± 1.5 | 78.4 ± 2.0 | 70.1 ± 1.7 | 64.5 ± 2.4 | 63.9 ± 1.5 |
| GraphMuon (published) | 79.2 ± 2.0 | 74.4 ± 2.4 | 75.3 ± 2.2 | 70.4 ± 2.2 | 60.7 ± 3.4 | 58.6 ± 2.3 |
| AdamW | 78.5 ± 1.9 | 58.0 ± 6.6 | 73.7 ± 2.5 | 65.7 ± 1.7 | 46.3 ± 7.7 | 56.3 ± 4.5 |
| Muon + normalised step | 79.6 ± 2.0 | 56.2 ± 11.3 | 72.4 ± 4.6 | 70.5 ± 1.7 | 42.1 ± 9.7 | 55.6 ± 6.6 |

The 2-layer columns use Glorot. "Normalised step" is Muon divided by *s*, with no graph metric and almost no floor.

![Accuracy against depth on CiteSeer](results/CiteSeer_figure_2.png)

The hypotheses, as differences in accuracy points with 95% intervals. *p* is Holm-adjusted for seven tests within each dataset; this adjustment was added after the runs and is not part of the decision rules.

| Hypothesis | Cora | p | CiteSeer | p |
|---|---|---|---|---|
| H1: Step normalisation helps more at depth 16 than at depth 2 (GCN, Glorot) | -22.1 [-29.3, -14.8] | <0.001 | -22.8 [-29.5, -16.1] | <0.001 |
| H2: At depth 16 it helps more under Glorot than under He (GCN) | -15.7 [-24.3, -7.1] | 0.013 | -14.2 [-21.3, -7.0] | 0.007 |
| H3: H1 also holds with no graph (MLP, Glorot) | -11.7 [-19.0, -4.3] | 0.023 | -8.8 [-15.6, -1.9] | 0.054 |
| H4: Normalisation helps more than the graph metric (GCN, Glorot, depth 16) | -22.1 [-29.8, -14.4] | <0.001 | -23.2 [-29.8, -16.6] | <0.001 |
| H5: Letting s differ between layers helps, compared with one shared s (GCN, Glorot, depth 16) | +14.0 [+0.5, +27.5] | 0.088 | -8.1 [-16.8, +0.6] | 0.128 |
| H6: Measuring s after graph propagation beats measuring it before (GCN, Glorot, depth 16) | +3.1 [-4.8, +11.0] | 0.396 | +0.9 [-4.8, +6.5] | 0.737 |
| H7: Removing the published floor on s helps (GCN, Glorot, depth 16) | -11.5 [-20.6, -2.4] | 0.057 | -15.4 [-23.1, -7.8] | 0.007 |

A negative number means the opposite of the hypothesis. H1 to H4 share the same 16-layer cell, so they are not independent pieces of evidence.

### Findings

I was expecting step normalisation to help deep networks. In my runs it did not help.

- With 16 layers and Glorot, Muon with normalised step got 56.2% on Cora and 42.1% on CiteSeer. Plain Muon got 77.9% and 64.5%.
- Published GraphMuon is better than AdamW here, but little below plain Muon.
- Network without graph (MLP) also got worse with normalised step, so it is not only a graph problem.

I don't know the exact reason yet. Next I want to try a bigger graph.

**Limits.** Two small citation graphs, 200 epochs, one graph-metric strength (γ = 0.3), and no biases or residual connections in the main runs. Accuracy is taken at the best validation epoch; some Muon runs become unstable after that epoch. GraphMuon is re-implemented here, and the paper's main claim, training speed on larger graphs, is not tested. The cause of the failure is not established.

## Files

| File | Purpose |
|---|---|
| [`graphmuon_depth.ipynb`](graphmuon_depth.ipynb) | The whole study, self-contained for Google Colab |
| [`graphmuon_depth_citeseer.ipynb`](graphmuon_depth_citeseer.ipynb) | The same study on CiteSeer |
| [`graphmuon.py`](graphmuon.py) | AdamW, Muon, GraphMuon and its variants |
| [`experiment.py`](experiment.py) | Data, model, batched trainer, learning-rate tuning, resumable runner |
| [`plan.py`](plan.py) | Every setting that is run, and the hypotheses |
| [`analysis.py`](analysis.py) | Decision rules, tables and figures |
| [`tests/`](tests/test_graphmuon.py) | Ten checks, including the paper's two theorems and this project's proposition |
| [`tools/`](tools/) | Builds the notebook from the modules; unpacks results from an executed notebook |

## Running

1. Open the notebook on a T4 GPU and choose **Run all**. It prints a time estimate before the main experiment.
2. Save the notebook, then run `python tools/extract_results.py [notebook]` to unpack the raw results and figures into `results/`.

Tests: `python tests/test_graphmuon.py` (needs PyTorch and pandas).

## Related work

- Hadad et al. (2026), [Module-Aware Optimization for Graph Neural Networks](https://arxiv.org/abs/2611.08379): introduces GraphMuon.
- Park et al. (2026), [Stop Blaming Aggregation in Deep GNNs Based on Incomplete Evidence](https://arxiv.org/abs/2506.04653): initialisation as a cause of failure at depth.
- Polly (2026), [The Drift Contract](https://arxiv.org/abs/2609.26811): Muon steps scaled by input size in deep MLPs, with He initialisation and layer-local losses.
- Alano (2026), [Muon on Graph Neural Networks](https://brunoalano.com/writing/muon-optimizer-gnns/): plain Muon against AdamW on deep GCNs.
