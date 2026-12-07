"""Paired comparison of SA-AGFS with every other strategy over the outer test folds.

* Nadeau-Bengio corrected resampled t-test and corrected 90% interval for the mean paired AP difference,
  Holm-adjusted over the comparisons of one survey; non-inferiority when the lower bound exceeds -margin.
* Friedman test, average ranks and the Nemenyi critical difference (Demsar 2006) are descriptive only,
  because the outer folds overlap.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

# Studentised range / sqrt(2) at alpha = 0.05 for k compared strategies (Demsar 2006).
Q_ALPHA_005 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
               10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426}


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for paired fold-level scores a and b."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    v = np.var(d, ddof=1)
    if v == 0:
        return 0.0, 1.0
    t = d.mean() / math.sqrt((1 / J + n_test / n_train) * v)
    return t, 2 * stats.t.sf(abs(t), J - 1)


def holm(pvals):
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def corrected_ci(a, b, n_train, n_test, level=0.90):
    """Corrected resampled interval for the mean paired difference a - b."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    half = stats.t.ppf(0.5 + level / 2, J - 1) * math.sqrt((1 / J + n_test / n_train) * np.var(d, ddof=1))
    return d.mean() - half, d.mean() + half


def compare_methods(results, methods, methods_rank, ni_margin, reference="SA-AGFS"):
    """Table 7: paired differences of ``reference`` minus every other strategy, per survey.

    methods: strategies compared with the reference; methods_rank: strategies entering the descriptive
    Friedman / Nemenyi analysis. Returns (table, {dataset: average ranks}).
    """
    rows, ranks_all = [], {}
    for d in results.dataset.unique():
        sub = results[(results.dataset == d) & results.method.isin(methods)]
        P = sub.pivot_table(index=["repeat", "fold"], columns="method", values="AP")[methods]
        mr = [m for m in methods_rank if m in P.columns]
        if len(mr) >= 3:
            fr = stats.friedmanchisquare(*[P[m].values for m in mr])
            fr_stat, fr_p = fr.statistic, fr.pvalue
        else:
            fr_stat = fr_p = np.nan
        ranks = P[mr].rank(axis=1, ascending=False).mean()
        ranks_all[d] = ranks
        k_s = len(mr)
        cd = Q_ALPHA_005[k_s] * math.sqrt(k_s * (k_s + 1) / (6 * len(P))) if k_s in Q_ALPHA_005 else np.nan
        n_tr, n_te = sub.n_train.mean(), sub.n_test.mean()
        comps = [m for m in methods if m != reference]
        tp = [corrected_ttest(P[reference], P[m], n_tr, n_te) for m in comps]
        adj = holm([x[1] for x in tp])
        for m, (tval, pval), pa in zip(comps, tp, adj):
            lo, hi = corrected_ci(P[reference], P[m], n_tr, n_te)
            rows.append(dict(dataset=d, comparator=m, mean_diff_AP=(P[reference] - P[m]).mean(),
                             ci90_low=lo, ci90_high=hi, non_inferior=bool(lo > -ni_margin),
                             t=tval, p=pval, p_holm=pa,
                             avg_rank_comparator=ranks.get(m, np.nan), avg_rank_SA_AGFS=ranks.get(reference, np.nan),
                             friedman_chi2=fr_stat, friedman_p=fr_p, nemenyi_CD=cd))
    return pd.DataFrame(rows), ranks_all


def format_table7(t7):
    """Manuscript layout: difference [90% CI]; Holm p to three decimals (from unrounded fold-level AP)."""
    t7 = t7.copy()
    t7["cell"] = t7.apply(lambda r: f"{r.mean_diff_AP:+.3f} [{r.ci90_low:.3f}, {r.ci90_high:.3f}]; p = "
                          + ("<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"), axis=1)
    return t7.pivot(index="comparator", columns="dataset", values="cell")
