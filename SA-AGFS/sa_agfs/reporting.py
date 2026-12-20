"""Tables of the manuscript, computed from the saved per-fold results.

All functions read ``results_per_fold.csv`` (and ``sensitivity_per_fold.csv``), so tables can be rebuilt
without rerunning the experiments.
"""
import json
import os

import numpy as np
import pandas as pd

from .config import ABLATIONS, CONFIG, METHODS, METHODS_ORIG
from .stability import mean_jaccard, nogueira_stability, stability_from_strings
from .statistics import compare_methods, format_table7


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def selections_from_results(results):
    """{dataset: {method: [selected questions per outer fold]}} in run order."""
    out = {}
    for (d, m), g in results.groupby(["dataset", "method"], sort=False):
        out.setdefault(d, {})[m] = [s.split("|") for s in g["selected"]]
    return out


def universe_by_dataset(results):
    """Candidate questions of every survey."""
    return {d: g["universe"].iloc[0].split("|") for d, g in results.groupby("dataset", sort=False)}


def summary_table(results, methods):
    """Mean (SD) AP, ROC-AUC, Brier, subset size, time, Nogueira stability and Jaccard per strategy."""
    sels, uni = selections_from_results(results), universe_by_dataset(results)
    stab = []
    for d in uni:
        for m in methods:
            if m not in sels[d]:
                continue
            sets = sels[d][m]
            Z = np.array([[c in s for c in uni[d]] for s in sets], dtype=float)
            stab.append(dict(dataset=d, method=m, phi=nogueira_stability(Z), jaccard=mean_jaccard(sets)))
    return results.groupby(["dataset", "method"]).agg(
        AP_m=("AP", "mean"), AP_s=("AP", "std"), ROC_m=("ROC_AUC", "mean"), ROC_s=("ROC_AUC", "std"),
        Brier_m=("Brier", "mean"), nsel_m=("n_selected", "mean"), nsel_s=("n_selected", "std"),
        time_m=("select_time_s", "mean")).reset_index().merge(pd.DataFrame(stab), on=["dataset", "method"])


def table5(agg, methods, datasets):
    """Table 5: predictive performance, mean ± SD over the outer folds."""
    t = pd.DataFrame({"Method": methods})
    for d in datasets:
        a = agg[agg.dataset == d].set_index("method")
        t[f"{d} AP"] = [fmt(a.loc[m, "AP_m"], a.loc[m, "AP_s"]) for m in methods]
        t[f"{d} ROC-AUC"] = [fmt(a.loc[m, "ROC_m"], a.loc[m, "ROC_s"]) for m in methods]
    return t


def table6(agg, methods, datasets):
    """Table 6 / Supplementary Table S3: subset size, stability, Jaccard similarity and selection time."""
    t = pd.DataFrame({"Method": methods})
    for d in datasets:
        a = agg[agg.dataset == d].set_index("method")
        t[f"{d} #var"] = [f"{a.loc[m, 'nsel_m']:.1f}" for m in methods]
        t[f"{d} Phi"] = [f"{a.loc[m, 'phi']:.3f}" if not np.isnan(a.loc[m, "phi"]) else "-" for m in methods]
        t[f"{d} Jacc"] = [f"{a.loc[m, 'jaccard']:.3f}" for m in methods]
        t[f"{d} time(s)"] = [f"{a.loc[m, 'time_m']:.1f}" for m in methods]
    return t


def table8(agg, sels, datasets):
    """Table 8: ablation (AP, stability, number of questions, Jaccard overlap with SA-AGFS per fold)."""
    abl = ["SA-AGFS"] + ABLATIONS
    t = pd.DataFrame({"Variant": abl})
    for d in datasets:
        a = agg[agg.dataset == d].set_index("method")
        t[f"{d} AP"] = [fmt(a.loc[m, "AP_m"], a.loc[m, "AP_s"]) for m in abl]
        t[f"{d} AP (4 dp)"] = [f"{a.loc[m, 'AP_m']:.4f}" for m in abl]
        t[f"{d} Phi"] = [f"{a.loc[m, 'phi']:.3f}" for m in abl]
        t[f"{d} #var"] = [f"{a.loc[m, 'nsel_m']:.1f}" for m in abl]
        base = sels[d]["SA-AGFS"]
        t[f"{d} Jaccard vs SA-AGFS"] = [
            f"{np.mean([len(set(x) & set(z)) / len(set(x) | set(z)) for x, z in zip(base, sels[d][m])]):.3f}"
            for m in abl]
    return t


def table9(results, methods=("NONE", "XGB-Adaptive", "SA-AGFS")):
    """Table 9: operating point, mean (SD) over folds, for the main and the nested OOF thresholds."""
    cols9 = ["threshold", "t_recall", "t_precision", "t_specificity", "t_alert_rate", "t_F2", "t_MCC", "Brier"]
    ncols9 = ["threshold_nested", "n_recall", "n_precision", "n_specificity", "n_alert_rate", "n_F2", "n_MCC"]
    rows = []
    for (d, m), g_ in results[results.method.isin(methods)].groupby(["dataset", "method"]):
        row = dict(dataset=d, method=m, rule="Eq. 9 (main OOF)")
        for c in cols9:
            row[c] = f"{g_[c].mean():.3f} ({g_[c].std():.3f})"
        row["folds_spec_ge_floor"] = f"{int((g_['t_specificity'] >= CONFIG['MIN_SPECIFICITY']).sum())}/{len(g_)}"
        rows.append(row)
        if "n_recall" in g_ and g_["n_recall"].notna().any():
            rown = dict(dataset=d, method=m, rule="Eq. 9 (nested OOF)")
            for c, cn in zip(cols9, ncols9 + ["Brier"]):
                rown[c] = f"{g_[cn].mean():.3f} ({g_[cn].std():.3f})"
            rown["folds_spec_ge_floor"] = f"{int((g_['n_specificity'] >= CONFIG['MIN_SPECIFICITY']).sum())}/{len(g_)}"
            rows.append(rown)
    return pd.DataFrame(rows)


def table10(results, sens):
    """Table 10 and Supplementary Table S4: SA-AGFS and NONE under every sensitivity check."""
    rows = []
    main = results[results.method.isin(["NONE", "SA-AGFS"])].assign(check="reference")
    for (chk, d), g_ in pd.concat([main, sens]).groupby(["check", "dataset"]):
        sa, no = g_[g_.method == "SA-AGFS"], g_[g_.method == "NONE"]
        ap_col = "AP_w" if chk == "f_weighted" else "AP"
        rows.append(dict(check=chk, dataset=d, SA_AGFS_AP=round(sa[ap_col].mean(), 3),
                         NONE_AP=round(no[ap_col].mean(), 3) if len(no) else np.nan,
                         SA_AGFS_stability=round(stability_from_strings(sa["selected"], sa["universe"].iloc[0]), 2)
                         if len(sa) else np.nan,
                         SA_AGFS_k=round(sa["n_selected"].mean(), 1)))
    return pd.DataFrame(rows)


def k_agreement(results, sens):
    """Agreement of k* between the main inner-size rule and the frequency-based rule (check a)."""
    ka = (results[results.method == "SA-AGFS"][["dataset", "repeat", "fold", "k", "AP"]]
          .merge(sens[sens.check == "a_consistent_inner"][["dataset", "repeat", "fold", "k", "AP"]],
                 on=["dataset", "repeat", "fold"], suffixes=("_main", "_consistent")))
    return ka.groupby("dataset").apply(lambda g_: pd.Series(dict(
        k_agreement=f"{int((g_.k_main == g_.k_consistent).sum())}/{len(g_)}",
        mean_abs_k_diff=(g_.k_main - g_.k_consistent).abs().mean(),
        mean_AP_diff=(g_.AP_consistent - g_.AP_main).mean())))


def paper_numbers(agg, t7, methods, universe):
    """Values quoted in the text of the manuscript."""
    numbers = {}
    for d in universe:
        a = agg[agg.dataset == d].set_index("method")
        best_comp = a.loc[[m for m in methods if m != "SA-AGFS"], "AP_m"].idxmax()
        none = t7[(t7.dataset == d) & (t7.comparator == "NONE")]
        numbers[d] = dict(
            SA_AGFS_AP=round(a.loc["SA-AGFS", "AP_m"], 3), SA_AGFS_AP_sd=round(a.loc["SA-AGFS", "AP_s"], 3),
            NONE_AP=round(a.loc["NONE", "AP_m"], 3) if "NONE" in a.index else None,
            XGB_Adaptive_AP=round(a.loc["XGB-Adaptive", "AP_m"], 3) if "XGB-Adaptive" in a.index else None,
            best_comparator=best_comp, best_comparator_AP=round(a.loc[best_comp, "AP_m"], 3),
            SA_AGFS_phi=round(a.loc["SA-AGFS", "phi"], 3),
            XGB_Adaptive_phi=round(a.loc["XGB-Adaptive", "phi"], 3) if "XGB-Adaptive" in a.index else None,
            SA_AGFS_nvar=round(a.loc["SA-AGFS", "nsel_m"], 1), n_candidates=len(universe[d]),
            friedman_p=float(t7[t7.dataset == d].friedman_p.iloc[0]))
        if len(none):
            numbers[d].update(NONE_diff_CI90=[round(float(none.ci90_low.iloc[0]), 3), round(float(none.ci90_high.iloc[0]), 3)],
                              non_inferior_to_NONE=bool(none.non_inferior.iloc[0]))
    return numbers


def make_tables(out_dir):
    """Write every table from the saved results. Returns objects reused by the figures."""
    results = pd.read_csv(f"{out_dir}/results_per_fold.csv")
    present = list(results.method.unique())
    methods = [m for m in METHODS if m in present]
    methods_all = methods + [m for m in ABLATIONS if m in present]
    datasets = list(results.dataset.unique())
    uni, sels = universe_by_dataset(results), selections_from_results(results)

    agg = summary_table(results, methods_all)
    agg.to_csv(f"{out_dir}/summary_all.csv", index=False)
    table5(agg, methods, datasets).to_csv(f"{out_dir}/table5_benchmark_AP_ROC.csv", index=False)
    t6 = table6(agg, methods, datasets)
    t6.to_csv(f"{out_dir}/table6_stability_parsimony.csv", index=False)
    t6.to_csv(f"{out_dir}/tableS3_jaccard_time.csv", index=False)

    t7, ranks = None, {}
    if "SA-AGFS" in methods and len(methods) >= 2:
        t7, ranks = compare_methods(results, methods, [m for m in METHODS_ORIG if m in present], CONFIG["NI_MARGIN"])
        t7.to_csv(f"{out_dir}/table7_statistical_tests.csv", index=False)
        format_table7(t7).to_csv(f"{out_dir}/table7_formatted.csv")
        with open(f"{out_dir}/paper_numbers.json", "w") as fh:
            json.dump(paper_numbers(agg, t7, methods, uni), fh, indent=2)
    if all(m in present for m in ["SA-AGFS"] + ABLATIONS):
        table8(agg, sels, datasets).to_csv(f"{out_dir}/table8_ablation.csv", index=False)
    table9(results).to_csv(f"{out_dir}/table9_operating_point.csv", index=False)

    sens_path = f"{out_dir}/sensitivity_per_fold.csv"
    if os.path.exists(sens_path):
        sens = pd.read_csv(sens_path)
        t10 = table10(results, sens)
        t10.to_csv(f"{out_dir}/table10_sensitivity.csv", index=False)
        is_s4 = t10.check.str.startswith(("lambda", "grid"))
        t10[~is_s4].to_csv(f"{out_dir}/table10_main_checks.csv", index=False)
        t10[is_s4].to_csv(f"{out_dir}/tableS4_lambda_grid.csv", index=False)
        if (sens.check == "a_consistent_inner").any():
            k_agreement(results, sens).to_csv(f"{out_dir}/k_agreement.csv")
    return dict(results=results, agg=agg, t7=t7, ranks=ranks, selections=sels, universe=uni,
                methods=methods, datasets=datasets)
