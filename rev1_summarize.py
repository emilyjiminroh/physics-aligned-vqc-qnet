"""Summaries for the revision experiments (reads results_rev1/*.csv)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results_rev1"
pd.set_option("display.width", 250)


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.4f}+-{x.std(ddof=1):.4f}"


def part_a(seeds, tag):
    met = pd.read_csv(OUT / "scenario_metrics.csv")
    dec = pd.read_csv(OUT / "scenario_decisions.csv")
    met, dec = met[met.seed.isin(seeds)], dec[dec.seed.isin(seeds)]
    print(f"## A metrics seeds {tag}")
    for (sc, mo), g in met.groupby(["scenario", "model"]):
        if g.seed.nunique() < len(seeds):
            continue
        print(f"{sc} | {mo} | n {len(g)} | r2 {ms(g.r2)} | regret {ms(g.regret)} | kendall {ms(g.kendall)}")
    print(f"## A decisions seeds {tag}")
    for sc, d in dec.groupby("scenario"):
        models = [m for m in d.model.unique() if d[d.model == m].seed.nunique() == len(seeds)]
        for mo in models:
            g = d[d.model == mo]
            miss = g[g.pick_idx != g.best_idx]
            rel = (g.u_best - g.u_pick) / (g.u_best + 1e-12)
            relm = (miss.u_best - miss.u_pick) / (miss.u_best + 1e-12)
            print(f"{sc} | {mo} | groups {len(g)} | top1 {np.mean(g.pick_idx == g.best_idx):.4f} | "
                  f"top2 {np.mean(g.pick_rank <= 2):.4f} | regret {rel.mean():.4f} | "
                  f"loss_when_miss mean {relm.mean():.4f} median {relm.median():.4f} | "
                  f"yield_retained {g.u_pick.sum() / g.u_best.sum():.4f} | "
                  f"random_retained {g.u_mean.sum() / g.u_best.sum():.4f}")
        for a, b in [("VQC", "TrigPoly"), ("VQC", "SIREN-matched"), ("SIREN-matched", "TrigPoly")]:
            if a not in models or b not in models:
                continue
            ga = d[d.model == a].set_index(["seed", "group"])
            gb = d[d.model == b].set_index(["seed", "group"]).loc[ga.index]
            dis = ga.pick_idx.values != gb.pick_idx.values
            ua, ub, ubest = ga.u_pick.values, gb.u_pick.values, ga.u_best.values
            both_hit = (ga.pick_idx.values == ga.best_idx.values) & (gb.pick_idx.values == gb.best_idx.values)
            both_miss = (ga.pick_idx.values != ga.best_idx.values) & (gb.pick_idx.values != gb.best_idx.values)
            a_better = dis & (ua > ub + 1e-12)
            b_better = dis & (ub > ua + 1e-12)
            la = ((ubest - ua) / (ubest + 1e-12))
            lb = ((ubest - ub) / (ubest + 1e-12))
            print(f"{sc} | PAIR {a} vs {b} | disagree {dis.mean():.4f} | both_hit {both_hit.mean():.4f} | "
                  f"both_miss {both_miss.mean():.4f} | when_disagree: {a}_better {a_better.sum() / max(dis.sum(), 1):.4f} "
                  f"{b}_better {b_better.sum() / max(dis.sum(), 1):.4f} | loss_on_disagree {a} {la[dis].mean():.4f} "
                  f"{b} {lb[dis].mean():.4f} | per-seed disagree "
                  + " ".join(f"{dis[ga.index.get_level_values(0) == s].mean():.3f}" for s in seeds))


def part_b(seeds, tag):
    p = OUT / "c3_n50_paired_metrics.csv"
    if not p.exists():
        return
    met = pd.read_csv(p)
    met = met[met.seed.isin(seeds)]
    if met.groupby("model").seed.nunique().min() < len(seeds) or met.model.nunique() < 3:
        print(f"## B seeds {tag}: incomplete")
        return
    print(f"## B paired 50-group seeds {tag}")
    piv_r = met.pivot(index="seed", columns="model", values="r2")
    piv_g = met.pivot(index="seed", columns="model", values="regret")
    for mo in piv_r.columns:
        print(f"{mo} | r2 {ms(piv_r[mo])} min {piv_r[mo].min():.4f} median {piv_r[mo].median():.4f} | "
              f"regret {ms(piv_g[mo])} max {piv_g[mo].max():.4f} median {piv_g[mo].median():.4f}")
    try:
        from scipy.stats import wilcoxon, ttest_rel
    except Exception:
        wilcoxon = ttest_rel = None
    for other in ["SIREN-matched", "TrigPoly"]:
        dr = piv_r["VQC"] - piv_r[other]
        dg = piv_g["VQC"] - piv_g[other]
        line = (f"VQC minus {other} | r2 diff {ms(dr)} wins {int((dr > 0).sum())}/{len(dr)} | "
                f"regret diff {ms(dg)} wins(lower) {int((dg < 0).sum())}/{len(dg)}")
        if wilcoxon is not None and len(dr) >= 6:
            line += (f" | wilcoxon p r2 {wilcoxon(dr).pvalue:.4f} regret {wilcoxon(dg).pvalue:.4f}"
                     f" | ttest p r2 {ttest_rel(piv_r['VQC'], piv_r[other]).pvalue:.4f}"
                     f" regret {ttest_rel(piv_g['VQC'], piv_g[other]).pvalue:.4f}")
        print(line)
    if len(seeds) <= 5:
        print(piv_r.round(4).to_string())
        print(piv_g.round(4).to_string())


part_a([0, 1, 2], "0-2")
part_a([0, 1, 2, 3, 4], "0-4")
part_b([0, 1, 2, 3, 4], "0-4")
