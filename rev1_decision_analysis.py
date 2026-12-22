"""Decision-level analysis (group-level decision records).

Re-uses, unmodified, the simulators, scorers and training routine defined in
final_physics_aligned_quantum_network_experiments.ipynb and adds:

  Part A  per-group decisions for the four scenarios at kappa = 1
          (200 training groups, 250 held-out groups, K = 8 candidates)
  Part B  paired 50-group comparison on the repeater-chain task at kappa = 1

Outputs are written to results_rev1/ and are resumable.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(8)

HERE = Path(__file__).resolve().parent
NB = HERE / "final_physics_aligned_quantum_network_experiments.ipynb"
OUT = HERE / "results_rev1"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- definitions
ns = {"display": lambda *a, **k: None, "__name__": "nbdefs"}
cells = json.load(open(NB))["cells"]
for i, cell in enumerate(cells[:17]):
    if cell["cell_type"] != "code" or i == 14:
        continue
    src = "".join(cell["source"])
    src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("%", "!")))
    exec(compile(src, f"cell{i}", "exec"), ns)

K = ns["K_CANDIDATES"]
EPOCHS = ns["EPOCHS"]
BATCH = ns["BATCH_SIZE"]
N_LAYERS = ns["N_LAYERS"]
N_TEST = ns["N_TEST"]
KAPPA = 1.0


def fit_predict(model_name, X_train, y_train, X_test, seed):
    torch.manual_seed(seed)
    model = ns["build_models"](X_train.shape[1], N_LAYERS, seed)[model_name]
    ns["train_torch_model"](model, X_train, y_train, epochs=EPOCHS, batch_size=BATCH, seed=seed)
    with torch.no_grad():
        return model(torch.as_tensor(X_test)).cpu().numpy()


def append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", index=False, header=not path.exists())


def done_keys(path, fields):
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(tuple(r) for r in df[fields].drop_duplicates().itertuples(index=False, name=None))


def group_rows(pred, u, gid, extra):
    rows = []
    for g in np.unique(gid):
        m = gid == g
        ug, pg = u[m], pred[m]
        best, pick = int(ug.argmax()), int(pg.argmax())
        order = np.argsort(-ug)
        rows.append({
            **extra,
            "group": int(g),
            "best_idx": best,
            "pick_idx": pick,
            "u_best": float(ug[best]),
            "u_pick": float(ug[pick]),
            "u_mean": float(ug.mean()),
            "u_second": float(ug[order[1]]),
            "pick_rank": int(np.where(order == pick)[0][0]) + 1,
        })
    return rows


# -------------------------------------------------------------------- Part A
A_MODELS = ["VQC", "TrigPoly", "SIREN-matched", "MLP-matched", "TrigPoly-pairwise"]
A_SEEDS = [0, 1, 2, 3, 4]
a_metrics, a_groups = OUT / "scenario_metrics.csv", OUT / "scenario_decisions.csv"
a_done = done_keys(a_metrics, ["scenario", "model", "seed"])

for scenario in ["S1-satQKD", "S2-recalib", "S3-revival", "S0-routing"]:
    for seed in A_SEEDS:
        X_tr, u_tr, _ = ns["make_scenario_groups"](scenario, 200, K, KAPPA, 1000 + seed, coupling="sum")
        X_te, u_te, g_te = ns["make_scenario_groups"](scenario, N_TEST, K, KAPPA, 9000 + seed, coupling="sum")
        y_tr, y_te = ns["standardise_targets"](u_tr, u_te)
        for name in A_MODELS:
            if (scenario, name, seed) in a_done:
                continue
            t0 = time.time()
            pred = fit_predict(name, X_tr, y_tr, X_te, seed)
            met = ns["evaluate_predictions"](pred, y_te, g_te, u_te)
            extra = {"scenario": scenario, "model": name, "seed": seed}
            append(a_groups, group_rows(pred, u_te, g_te, extra))
            append(a_metrics, [{**extra, **met, "n_train": 200, "kappa": KAPPA}])
            print(f"[A] {scenario} {name} seed={seed} R2={met['r2']:.4f} regret={met['regret']:.4f} "
                  f"({time.time() - t0:.1f}s)", flush=True)

# -------------------------------------------------------------------- Part B
B_MODELS = ["VQC", "SIREN-matched", "TrigPoly"]
B_SEEDS = [0, 1, 2, 3, 4]
b_metrics, b_groups = OUT / "c3_n50_paired_metrics.csv", OUT / "c3_n50_paired_decisions.csv"
b_done = done_keys(b_metrics, ["model", "seed"])
cfg = {"phase_depth": 0.6}

for seed in B_SEEDS:
    X_tr, u_tr, _ = ns["make_c3_dataset"](50, K, KAPPA, 1000 + seed, cfg=cfg)
    X_te, u_te, g_te = ns["make_c3_dataset"](N_TEST, K, KAPPA, 9000 + seed, cfg=cfg)
    y_tr, y_te = ns["standardise_targets"](u_tr, u_te)
    for name in B_MODELS:
        if (name, seed) in b_done:
            continue
        t0 = time.time()
        pred = fit_predict(name, X_tr, y_tr, X_te, seed)
        met = ns["evaluate_predictions"](pred, y_te, g_te, u_te)
        extra = {"model": name, "seed": seed}
        append(b_groups, group_rows(pred, u_te, g_te, extra))
        append(b_metrics, [{**extra, **met, "n_train": 50, "kappa": KAPPA}])
        print(f"[B] n=50 {name} seed={seed} R2={met['r2']:.4f} regret={met['regret']:.4f} "
              f"({time.time() - t0:.1f}s)", flush=True)

print("ALL DONE", flush=True)
