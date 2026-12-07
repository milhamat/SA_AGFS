"""Variable rankers. All scores are defined over source survey questions: one-hot dummy columns are
aggregated back to the question that produced them, so a categorical question is kept or dropped whole."""
import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from .config import CONFIG
from .models import HAS_XGB, build_pre, group_map, make_model, split_cols, xgb
from .resampling import strat_subsample


def tree_scores(X, y, num, cat, seed, want_shap=True, shap_rows=3000):
    """XGBoost total gain and mean |TreeSHAP| summed over the dummies of each source question."""
    pre = build_pre(num, cat)
    A = pre.fit_transform(X[num + cat])
    gm = group_map(pre, num, cat)
    if HAS_XGB:
        m = make_model(seed).fit(A, y)
        gain = np.asarray(m.feature_importances_, dtype=float)
        shapv = gain
        if want_shap:
            r = np.random.default_rng(seed)
            idx = r.choice(len(y), size=min(shap_rows, len(y)), replace=False)
            contrib = m.get_booster().predict(xgb.DMatrix(A[idx]), pred_contribs=True)[:, :-1]
            shapv = np.abs(contrib).mean(0)
    else:
        et = ExtraTreesClassifier(n_estimators=150, min_samples_leaf=5, random_state=seed, n_jobs=-1).fit(A, y)
        gain = shapv = et.feature_importances_

    def agg(v):
        return pd.Series(v).groupby(gm).sum().reindex(num + cat).fillna(0.0)

    return agg(gain), agg(shapv)


def ordinal_matrix(X, data, cols=None):
    """Integer codes for categorical questions, median-imputed values for numeric ones."""
    cols = cols or data.cols
    Z, disc = np.zeros((len(X), len(cols))), []
    for j, c in enumerate(cols):
        s = X[c]
        if c in data.cat_cols:
            Z[:, j] = pd.factorize(s.fillna("__missing__"))[0]
            disc.append(True)
        else:
            Z[:, j] = s.fillna(s.median() if s.notna().any() else 0).values
            disc.append(False)
    return Z, np.array(disc)


def discretize(X, data, q=5):
    """Five rank-based quantile bins for numeric questions (duplicate edges dropped); missing = own level."""
    D = np.zeros((len(X), len(data.cols)), dtype=int)
    for j, c in enumerate(data.cols):
        s = X[c]
        if c in data.cat_cols:
            D[:, j] = pd.factorize(s.fillna("__missing__"))[0]
        else:
            b = pd.qcut(s.rank(method="first"), q=min(q, max(1, s.nunique())), labels=False, duplicates="drop")
            D[:, j] = b.fillna(-1).astype(int).values
    return D


def score_mi(X, y, data, seed):
    """Mutual information: kNN estimator (3 neighbours) for numeric, discrete estimator for categorical."""
    Z, disc = ordinal_matrix(X, data)
    return pd.Series(mutual_info_classif(Z, y, discrete_features=disc, random_state=seed, n_neighbors=3),
                     index=data.cols)


def score_chi2(X, y, data, seed):
    """Cramer's V of a chi-square test without continuity correction; no merging of sparse cells."""
    D = discretize(X, data)
    out = []
    for j in range(D.shape[1]):
        tab = pd.crosstab(D[:, j], y).values
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            out.append(0.0)
            continue
        chi2 = stats.chi2_contingency(tab, correction=False)[0]
        out.append(math.sqrt(chi2 / (tab.sum() * (min(tab.shape) - 1))))
    return pd.Series(out, index=data.cols)


def score_mrmr(X, y, data, seed, max_rows=20000):
    """Greedy mRMR with the MID criterion (Peng et al. 2005); score decreases with selection order."""
    r = np.random.default_rng(seed)
    if len(y) > max_rows:
        idx = strat_subsample(y, max_rows, r)
        X, y = X.iloc[idx], y[idx]
    rel = score_mi(X, y, data, seed).values
    D = discretize(X, data)
    d = len(data.cols)
    cache = {}

    def red(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            cache[key] = mutual_info_score(D[:, a], D[:, b])
        return cache[key]

    chosen = [int(np.argmax(rel))]
    remaining = [j for j in range(d) if j != chosen[0]]
    while remaining:
        crit = [rel[j] - np.mean([red(j, s) for s in chosen]) for j in remaining]
        pick = remaining[int(np.argmax(crit))]
        chosen.append(pick)
        remaining.remove(pick)
    score = np.zeros(d)
    for pos, j in enumerate(chosen):
        score[j] = d - pos
    return pd.Series(score, index=data.cols)


def score_gain(X, y, data, seed):
    return tree_scores(X, y, data.num_cols, data.cat_cols, seed, want_shap=False)[0].reindex(data.cols)


def score_shap(X, y, data, seed):
    return tree_scores(X, y, data.num_cols, data.cat_cols, seed, want_shap=True)[1].reindex(data.cols)


def score_rfe(X, y, data, seed):
    """Group-level recursive feature elimination with XGBoost gain (Guyon et al. 2002)."""
    remaining, score, pos = list(data.cols), {}, 0
    while len(remaining) > 1:
        num, cat = split_cols(remaining, data)
        g = tree_scores(X, y, num, cat, seed, want_shap=False)[0].reindex(remaining).values
        n_drop = max(1, int(round(CONFIG["RFE_STEP"] * len(remaining))))
        n_drop = min(n_drop, len(remaining) - 1)
        for j in np.argsort(g, kind="stable")[:n_drop]:
            score[remaining[j]] = pos
            pos += 1
        drop = {remaining[j] for j in np.argsort(g, kind="stable")[:n_drop]}
        remaining = [c for c in remaining if c not in drop]
    score[remaining[0]] = pos
    return pd.Series(score).reindex(data.cols)


def score_rfpi(X, y, data, seed):
    """Random-forest permutation importance (AP loss) on a held-out quarter of the selection data."""
    tr, va = next(StratifiedShuffleSplit(1, test_size=0.25, random_state=seed).split(np.zeros(len(y)), y))
    pipe = Pipeline([("pre", build_pre(data.num_cols, data.cat_cols)),
                     ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=CONFIG["N_JOBS"],
                                                   class_weight="balanced_subsample", random_state=seed))])
    pipe.fit(X.iloc[tr][data.cols], y[tr])
    r = permutation_importance(pipe, X.iloc[va][data.cols], y[va], scoring="average_precision",
                               n_repeats=5, random_state=seed, n_jobs=1)
    return pd.Series(r.importances_mean, index=data.cols)


def consensus_rank(score_dict):
    """Average rank (1 = most important) across base rankers; ties receive their average rank."""
    R = np.vstack([stats.rankdata(-np.asarray(v, dtype=float)) for v in score_dict.values()])
    return R.mean(0)


def consensus_scores(X, y, data, seed):
    """Consensus of gain, |TreeSHAP| and MI as a score (higher = better), used by Consensus-TopK."""
    gain, shapv = tree_scores(X, y, data.num_cols, data.cat_cols, seed, want_shap=True)
    rk = consensus_rank({"gain": gain.reindex(data.cols).values, "shap": shapv.reindex(data.cols).values,
                         "mi": score_mi(X, y, data, seed).values})
    return pd.Series(-rk, index=data.cols)


# Strategies that rank questions and choose k by inner-CV AP.
RANKERS = {"MI": score_mi, "CHI2": score_chi2, "mRMR": score_mrmr, "RFE-XGB": score_rfe,
           "RF-PI": score_rfpi, "XGB-Adaptive": score_gain, "SHAP-TopK": score_shap,
           "Consensus-TopK": consensus_scores}
