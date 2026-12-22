# Physics-Aligned Policy Scoring for Phase-Sensitive Quantum-Network Control

Code and result files for the article
"Where Variational Quantum Circuits Matter in Quantum-Network Control:
Physics-Aligned Policy Scoring for Phase-Sensitive Decisions"
(E. J. Roh, H. Lee, H. Ahn, S. Park, and J. Kim).

## Contents

| Path | Purpose |
|---|---|
| `final_physics_aligned_quantum_network_experiments.ipynb` | Simulators (repeater chain, satellite QKD, fiber recalibration, memory revival), all scorers (ReLU MLP, SIREN, RFF, TrigPoly family, VQC family), training, metrics, and the sweeps behind Fig. 2, Fig. 3, Fig. 4, and Table II |
| `plot_final_paper_figures.ipynb` | Regenerates the figures from `results_final/` |
| `rev1_decision_analysis.py` | Group-level decision records for the four scenarios and the paired 50-group comparison |
| `rev1_summarize.py` | Regret, top-1 selection rate, disagreement rate, and retained-yield summaries |
| `results_final/` | Per-seed CSV files of the main sweeps |
| `results_rev1/` | Per-seed and per-group CSV files of the decision-level analysis |
| `paper_plot_data/` | Plot-ready CSV files written by `plot_final_paper_figures.ipynb` |
| `requirements.txt` | Package versions used for the reported runs |

## Environment

Python 3.10, PyTorch (CPU is sufficient), NumPy, pandas, scikit-learn, SciPy, matplotlib.
The VQC is simulated with an exact state vector written in PyTorch; no quantum SDK is required.

```
pip install -r requirements.txt
```

## Protocol

* Policy group: one sampled network state with K = 8 candidate policies.
* Training groups use random stream `1000 + seed`; the 250 held-out groups use `9000 + seed`.
  All scorers in a comparison share the same training and held-out groups.
* Targets: `log1p(u / std(u_train))`, standardized with training statistics.
* Optimizer: Adam, learning rate 0.05, cosine annealing, 150 epochs, batch size 512, MSE loss.
* VQC: 8 qubits (one per feature), 4 re-uploading layers, CNOT ring, Pauli-Z readout, 137 parameters.
* Normalized decision regret of a group: `(u_best - u_selected) / u_best`, averaged over held-out groups.

## Reproducing the tables and figures

1. Run `final_physics_aligned_quantum_network_experiments.ipynb` with `RUN_MODE = "paper"`.
   Sweeps are resumable and append to `results_final/`.
2. Run `python rev1_decision_analysis.py`, then `python rev1_summarize.py`.
3. Run `plot_final_paper_figures.ipynb`.

Runs are deterministic for a fixed seed on CPU.

## Supplementary tables

The article limits the combined number of figures and tables to six, so the following tables are reported here.
All values are reproduced by `rev1_decision_analysis.py` and `rev1_summarize.py` (summary in `results_rev1/summary.txt`).
Normalized decision regret of a held-out group is `(u_best - u_selected) / u_best`; values are averaged over held-out groups.

### Table S1. Paired comparison at 50 training groups (repeater chain, kappa = 1)

Each split uses identical training and held-out groups for all scorers. The five splits correspond to the five seeds of the data-efficiency block of Table II.

| Split (seed) | R2 VQC | R2 SIREN | R2 TrigPoly | Regret VQC | Regret SIREN | Regret TrigPoly |
|---|---|---|---|---|---|---|
| 0 | 0.727 | 0.732 | 0.757 | 0.151 | 0.153 | 0.089 |
| 1 | 0.702 | 0.753 | 0.741 | 0.177 | 0.145 | 0.156 |
| 2 | 0.660 | 0.737 | 0.594 | 0.169 | 0.164 | 0.229 |
| 3 | 0.760 | 0.716 | 0.539 | 0.190 | 0.198 | 0.289 |
| 4 | 0.595 | 0.441 | 0.609 | 0.264 | 0.333 | 0.232 |
| Mean ± s.d. | 0.689 ± 0.064 | 0.676 ± 0.132 | 0.648 ± 0.096 | 0.190 ± 0.044 | 0.199 ± 0.078 | 0.199 ± 0.077 |
| Splits on which the VQC is better (of 5) | – | 2 | 2 | – | 3 | 2 |

### Table S2. Prediction and decision quality across scenarios (kappa = 1, 200 training groups, seeds 0–2, 750 held-out states)

"Loss when missed" is the mean relative utility loss over the states in which the best candidate is not selected. "Utility retained" is the total utility of the selected candidates divided by the total utility of the best candidates.

| Scenario | Scorer | Held-out R2 | Norm. regret | Best candidate selected | Loss when missed | Utility retained |
|---|---|---|---|---|---|---|
| Satellite QKD | VQC | 0.868 ± 0.029 | 0.144 ± 0.015 | 67.6% | 44.3% | 95.8% |
| | SIREN | 0.875 ± 0.015 | 0.159 ± 0.007 | 66.8% | 47.8% | 95.1% |
| | TrigPoly | 0.818 ± 0.028 | 0.175 ± 0.007 | 64.3% | 49.0% | 94.1% |
| | MLP-matched | 0.716 ± 0.074 | 0.198 ± 0.048 | 60.8% | 50.5% | 88.9% |
| Fiber recalibration | VQC | 0.931 ± 0.011 | 0.041 ± 0.005 | 70.9% | 14.1% | 97.9% |
| | SIREN | 0.942 ± 0.007 | 0.037 ± 0.010 | 71.5% | 13.0% | 97.5% |
| | TrigPoly | 0.912 ± 0.021 | 0.054 ± 0.003 | 69.3% | 17.6% | 97.1% |
| | MLP-matched | 0.817 ± 0.037 | 0.093 ± 0.020 | 63.5% | 25.3% | 92.4% |
| Memory revival | VQC | 0.922 ± 0.002 | 0.130 ± 0.027 | 76.1% | 54.5% | 98.2% |
| | SIREN | 0.921 ± 0.007 | 0.141 ± 0.010 | 76.9% | 61.1% | 98.4% |
| | TrigPoly | 0.896 ± 0.029 | 0.135 ± 0.018 | 76.0% | 56.1% | 97.6% |
| | MLP-matched | 0.896 ± 0.016 | 0.128 ± 0.021 | 76.4% | 54.3% | 97.5% |
| Repeater chain | VQC | 0.778 ± 0.003 | 0.117 ± 0.023 | 73.5% | 44.3% | 92.8% |
| | SIREN | 0.835 ± 0.004 | 0.103 ± 0.027 | 75.7% | 42.3% | 93.9% |
| | TrigPoly | 0.837 ± 0.017 | 0.101 ± 0.021 | 75.6% | 41.5% | 94.4% |

### Table S3. Satellite QKD: agreement between scorers over 750 held-out states

Columns three to five partition the states in which the two scorers select different configurations.

| Scorer pair (A vs. B) | Different configuration selected | A gives higher yield | B gives higher yield | Equal yield | Mean yield loss on these states (A / B) |
|---|---|---|---|---|---|
| VQC vs. TrigPoly | 31.5% of states | 42.4% | 27.5% | 30.1% | 31.6% / 41.6% |
| VQC vs. SIREN | 28.9% of states | 36.9% | 29.5% | 33.6% | 33.3% / 38.5% |

### Table S4. Experimental configuration

| Item | Setting |
|---|---|
| Framework | PyTorch, exact state-vector simulation of the VQC, CPU execution |
| Candidates per policy group (K) | 8 |
| Training groups | 200 (50, 100, 200, 400, 800 in the data sweep) |
| Held-out groups | 250 per seed, generated with a separate random stream |
| Seeds | 3 (Table II upper block, Figs. 3 and 4), 5 (data sweep and paired 50-group comparison) |
| Target | log(1 + u / std(u_train)), standardized with training statistics |
| Loss / optimizer | Mean squared error / Adam, learning rate 0.05, cosine annealing |
| Epochs / batch size | 150 / 512 |
| VQC | 8 qubits, 4 re-uploading layers, CNOT ring, Pauli-Z readout, 137 parameters |
| Matched classical scorers | MLP 141, SIREN 141, TrigPoly 141, TrigPoly-diag 145 parameters |
| Phase-frequency factor kappa | 0.25 to 3.0 in the sweep, 1.0 at the representative point |
