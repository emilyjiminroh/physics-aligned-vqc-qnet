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
