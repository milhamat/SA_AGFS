"""Merge the paper run (MICS, SSGI) with the revision run and build every table, figure and number of the revision."""
import glob
import json
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/sa-agfs-repo")
from sa_agfs.config import ABLATIONS, METHODS, METHODS_ORIG  # noqa: E402
from sa_agfs.stability import mean_jaccard, nogueira_stability  # noqa: E402
from sa_agfs.statistics import compare_methods  # noqa: E402

TASKS = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/sa_agfs_inass/rev_outputs/tasks"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/revres"
PAPER = "/mnt/user-data/uploads/sa_agfs_inass/outputs_paper"
os.makedirs(OUT, exist_ok=True)
DS = ["BDHS 2017-18", "MICS 2022", "SSGI 2024"]
NI = 0.01

# ------------------------------------------------------------------------------------------ load
rows, sels = [], {}
for p in sorted(glob.glob(os.path.join(TASKS, "*.pkl"))):
    o = pickle.load(open(p, "rb"))
    rows += o["rows"]
new = pd.DataFrame(rows)
new_main = new[new.check == "main"].copy()
sens = new[new.check != "main"].copy()

paper = pd.read_csv(f"{PAPER}/results_per_fold.csv")
paper_sel = json.load(open(f"{PAPER}/selected_variables_per_fold.json"))
paper = paper[paper.dataset.isin(["MICS 2022", "SSGI 2024"])].copy()
paper["check"] = "main"
paper = paper.sort_values(["dataset", "method", "repeat", "fold"])
paper["selected"] = None
paper["universe"] = None
for (d, m), g in paper.groupby(["dataset", "method"]):
    lst = paper_sel[d][m]
    assert len(lst) == len(g)
    paper.loc[g.index, "selected"] = ["|".join(s) for s in lst]
uni = {d: new_main[new_main.dataset == d].universe.iloc[0] for d in new_main.dataset.unique()}
paper["universe"] = paper.dataset.map(uni)

# ---------------------------------------------------------------- verification of the paper run
ver = []
for d in ["MICS 2022", "SSGI 2024"]:
    for m in ["NONE", "SA-AGFS"]:
        a = paper[(paper.dataset == d) & (paper.method == m)].set_index(["repeat", "fold"])
        b = new_main[(new_main.dataset == d) & (new_main.method == m)].set_index(["repeat", "fold"])
        j = a[["AP", "threshold", "selected"]].join(b[["AP", "threshold", "selected"]], rsuffix="_new", how="inner")
        ver.append(dict(dataset=d, method=m, folds=len(j), max_abs_AP_diff=float((j.AP - j.AP_new).abs().max()),
                        same_threshold=int((j.threshold == j.threshold_new).sum()),
                        same_subset=int((j.selected == j.selected_new).sum())))
ver = pd.DataFrame(ver)
ver.to_csv(f"{OUT}/verification_paper_run.csv", index=False)
print(ver.to_string(index=False))

# every strategy of every survey now comes from the same run of the released code
main = new_main.copy()
main = main[main.dataset.isin(DS)]
main.to_csv(f"{OUT}/results_main.csv", index=False)
sens.to_csv(f"{OUT}/results_sensitivity.csv", index=False)


# -------------------------------------------------------------------------------------- tables
def stab(g, d):
    U = uni[d].split("|")
    Z = np.array([[c in s.split("|") for c in U] for s in g["selected"]], dtype=float)
    return nogueira_stability(Z)


summ = []
for (d, m), g in main.groupby(["dataset", "method"]):
    summ.append(dict(dataset=d, method=m, AP=g.AP.mean(), AP_sd=g.AP.std(), ROC=g.ROC_AUC.mean(), ROC_sd=g.ROC_AUC.std(),
                     Brier=g.Brier.mean(), nsel=g.n_selected.mean(), nsel_sd=g.n_selected.std(),
                     nsel_min=g.n_selected.min(), nsel_max=g.n_selected.max(), phi=stab(g, d),
                     jacc=mean_jaccard([set(s.split("|")) for s in g.selected]), time=g.select_time_s.mean(),
                     prevalence=g.prevalence.mean(), folds=len(g)))
summ = pd.DataFrame(summ)
summ.to_csv(f"{OUT}/summary.csv", index=False)

complete = [d for d in DS if set(METHODS) <= set(main[main.dataset == d].method)]
print("complete surveys:", complete)
t7, ranks = compare_methods(main[main.dataset.isin(complete)], METHODS, METHODS_ORIG, NI)
t7.to_csv(f"{OUT}/table7.csv", index=False)
json.dump({d: r.to_dict() for d, r in ranks.items()}, open(f"{OUT}/ranks.json", "w"), indent=1)

# Table 8: ablation with Jaccard overlap against SA-AGFS in the same fold
abl = ["SA-AGFS"] + ABLATIONS
t8 = []
for d in DS:
    base = main[(main.dataset == d) & (main.method == "SA-AGFS")].set_index(["repeat", "fold"]).selected
    for m in abl:
        g = main[(main.dataset == d) & (main.method == m)].set_index(["repeat", "fold"])
        if not len(g):
            continue
        jac = np.mean([len(set(base[k].split("|")) & set(g.selected[k].split("|"))) /
                       len(set(base[k].split("|")) | set(g.selected[k].split("|"))) for k in g.index if k in base.index])
        s = summ[(summ.dataset == d) & (summ.method == m)].iloc[0]
        t8.append(dict(dataset=d, variant=m, AP=s.AP, phi=s.phi, nsel=s.nsel, jaccard_vs_sa=jac,
                       n_dummies=g.n_dummies.mean() if "n_dummies" in g else np.nan))
t8 = pd.DataFrame(t8)
t8.to_csv(f"{OUT}/table8.csv", index=False)

# Table 9: operating points
t9 = []
for d in DS:
    for m in ["NONE", "XGB-Adaptive", "SA-AGFS"]:
        g = main[(main.dataset == d) & (main.method == m)]
        row = dict(dataset=d, method=m, rule="main")
        for c in ["threshold", "t_recall", "t_precision", "t_specificity", "t_alert_rate", "t_F2", "t_MCC", "Brier"]:
            row[c] = g[c].mean()
            row[c + "_sd"] = g[c].std()
        row["floor_met"] = int((g.t_specificity >= 0.60 - 1e-12).sum())
        row["oof_feasible"] = int(g.threshold_feasible.sum())
        t9.append(row)
        if "n_recall" in g and g.n_recall.notna().any():
            rown = dict(dataset=d, method=m, rule="nested")
            for c, cn in zip(["threshold", "t_recall", "t_precision", "t_specificity", "t_alert_rate", "t_F2", "t_MCC"],
                             ["threshold_nested", "n_recall", "n_precision", "n_specificity", "n_alert_rate", "n_F2", "n_MCC"]):
                rown[c] = g[cn].mean()
                rown[c + "_sd"] = g[cn].std()
            rown["Brier"] = g.Brier.mean()
            rown["Brier_sd"] = g.Brier.std()
            rown["floor_met"] = int((g.n_specificity >= 0.60 - 1e-12).sum())
            rown["threshold_change"] = (g.threshold_nested - g.threshold).abs().mean()
            rown["recall_change"] = (g.n_recall - g.t_recall).mean()
            rown["spec_change"] = (g.n_specificity - g.t_specificity).mean()
            t9.append(rown)
t9 = pd.DataFrame(t9)
t9.to_csv(f"{OUT}/table9.csv", index=False)

# Table 10 and S4
ref = main[main.method.isin(["NONE", "SA-AGFS"])].assign(check="reference")
t10 = []
for (chk, d), g in pd.concat([ref, sens]).groupby(["check", "dataset"]):
    sa, no = g[g.method == "SA-AGFS"], g[g.method == "NONE"]
    apc = "AP_w" if chk == "f_weighted" else "AP"
    row = dict(check=chk, dataset=d, folds=len(sa), SA_AP=sa[apc].mean(), NONE_AP=no[apc].mean() if len(no) else np.nan,
               SA_phi=stab(sa, d) if chk not in ("d_no_measures", "e_no_designation_fields") else np.nan,
               SA_k=sa.n_selected.mean())
    if chk in ("d_no_measures", "e_no_designation_fields"):     # stability over the reduced universe
        U = sa.universe.iloc[0].split("|")
        Z = np.array([[c in s.split("|") for c in U] for s in sa.selected], dtype=float)
        row["SA_phi"] = nogueira_stability(Z)
    if len(no) == len(sa) and len(no):
        a = sa.set_index(["repeat", "fold"])[apc]
        b = no.set_index(["repeat", "fold"])[apc]
        dlt = (a - b).dropna()
        n_tr, n_te = sa.n_train.mean(), sa.n_test.mean()
        from scipy import stats
        J = len(dlt)
        if J > 1:
            half = stats.t.ppf(0.95, J - 1) * math.sqrt((1 / J + n_te / n_tr) * np.var(dlt, ddof=1))
            row.update(diff=dlt.mean(), ci_low=dlt.mean() - half, ci_high=dlt.mean() + half)
    t10.append(row)
t10 = pd.DataFrame(t10)
t10.to_csv(f"{OUT}/table10_all.csv", index=False)

ka = []
for d in DS:
    a = main[(main.dataset == d) & (main.method == "SA-AGFS")].set_index(["repeat", "fold"])
    b = sens[(sens.dataset == d) & (sens.check == "a_consistent_inner") & (sens.method == "SA-AGFS")].set_index(["repeat", "fold"])
    j = a[["k", "AP"]].join(b[["k", "AP"]], rsuffix="_a", how="inner")
    if len(j):
        ka.append(dict(dataset=d, folds=len(j), k_agree=int((j.k == j.k_a).sum()), mean_abs_k=float((j.k - j.k_a).abs().mean()),
                       AP_diff=float((j.AP_a - j.AP).mean())))
pd.DataFrame(ka).to_csv(f"{OUT}/k_agreement.csv", index=False)
print(pd.DataFrame(ka).to_string(index=False))
print(t10.round(3).to_string(index=False))
print("done", OUT)
