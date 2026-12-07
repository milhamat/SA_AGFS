"""SA-AGFS: consensus ranking, subsampling stability and a stability-penalised, one-SE choice of the
subset size, followed by a frequency-based final subset.

For every candidate size k in the grid K:
    J(k) = (1 - lambda) * AP(k) / max_k AP(k) + lambda * Phi(k)
where AP(k) is the mean inner-CV average precision and Phi(k) the Nogueira stability of the top-k
consensus subsets over B stratified half-samples. The smallest k whose J(k) lies within one standard
error of the maximum is retained, and the final subset holds the k questions selected most often over
the half-samples (ties broken by mean consensus rank, then by column order).
"""
import math

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score

from .config import CONFIG
from .models import HAS_XGB, build_pre, fit_predict_cols, group_map, make_model, xgb
from .rankers import consensus_rank, score_mi, tree_scores
from .resampling import cv_splits, k_grid, strat_subsample
from .stability import nogueira_stability


def frequency_orders(rows, y, g, score_fn, ks, B, seed, rng):
    """Top-k subsets by selection frequency over B half-samples of ``rows`` (the final-subset rule)."""
    n_units = None
    Z, rank_sum = {}, None
    for b in range(B):
        sub = rows[strat_subsample(y[rows], CONFIG["SUBSAMPLE_FRAC"], rng, None if g is None else g[rows])]
        rk = consensus_rank(score_fn(sub, seed + 1000 + b))
        if rank_sum is None:
            n_units = len(rk)
            rank_sum = np.zeros(n_units)
            Z = {k: np.zeros((B, n_units)) for k in ks}
        rank_sum += rk
        order = np.argsort(rk, kind="stable")
        for k in ks:
            Z[k][b, order[:k]] = 1
    return {k: np.lexsort((rank_sum / B, -Z[k].mean(0)))[:k] for k in ks}


def sa_agfs_core(n_units, score_fn, eval_fn, y, g, seed, lam, one_se):
    """Generic SA-AGFS over units (source questions or dummy columns).

    score_fn(rows, seed) -> {ranker: scores over units}; eval_fn(tr, va, unit_idx) -> AP.
    Returns the selected unit indices and the curves AP(k), Phi(k), J(k).
    """
    ks = k_grid(n_units, CONFIG["K_GRID_FRAC"])
    r = np.random.default_rng(seed)
    B = CONFIG["B_SUBSAMPLES"]
    Zk = {k: np.zeros((B, n_units)) for k in ks}
    rank_sum = np.zeros(n_units)
    for b in range(B):  # 1) subsampling stability of the consensus ranking
        rows = strat_subsample(y, CONFIG["SUBSAMPLE_FRAC"], r, g)
        rk = consensus_rank(score_fn(rows, seed + b))
        rank_sum += rk
        order = np.argsort(rk, kind="stable")
        for k in ks:
            Zk[k][b, order[:k]] = 1
    phi = np.array([nogueira_stability(Zk[k]) for k in ks])
    phi = np.nan_to_num(phi, nan=0.0)
    folds = cv_splits(y, g, CONFIG["INNER_FOLDS"], seed)
    ap = np.zeros((len(folds), len(ks)))
    for f, (tr, va) in enumerate(folds):  # 2) inner-CV accuracy of each subset size
        if CONFIG.get("CONSISTENT_INNER"):  # same rule as the final subset, formed inside the inner training fold
            subsets = frequency_orders(tr, y, g, score_fn, ks, CONFIG["B_INNER"], seed + 50 * f,
                                       np.random.default_rng(seed + f))
        else:  # main analysis: top-k of the fold-specific consensus rank
            order = np.argsort(consensus_rank(score_fn(tr, seed)), kind="stable")
            subsets = {k: order[:k] for k in ks}
        for j, k in enumerate(ks):
            ap[f, j] = eval_fn(tr, va, subsets[k])
    apm = ap.mean(0)
    J = (1 - lam) * apm / apm.max() + lam * phi  # 3) stability-penalised objective
    jb = int(np.argmax(J))
    se = (1 - lam) * ap[:, jb].std(ddof=1) / math.sqrt(len(folds)) / apm.max() if len(folds) > 1 else 0.0
    j_star = min(j for j in range(len(ks)) if J[j] >= J[jb] - se) if one_se else jb
    k_star = ks[j_star]
    pi = Zk[k_star].mean(0)  # 4) final subset: selection frequency, then mean consensus rank
    order = np.lexsort((rank_sum / B, -pi))
    return order[:k_star], dict(k=k_star, k_grid=ks, J=J.tolist(), phi=phi.tolist(), ap=apm.tolist(),
                                phi_star=float(phi[j_star]))


def select_sa_agfs(X, y, g, data, seed, lam=None, rankers=("gain", "shap", "mi"), one_se=True):
    """SA-AGFS on source survey questions (the proposed method)."""
    lam = CONFIG["LAMBDA"] if lam is None else lam

    def score_fn(rows, s):
        Xs, ys = X.iloc[rows], y[rows]
        out = {}
        if "gain" in rankers or "shap" in rankers:
            gain, shapv = tree_scores(Xs, ys, data.num_cols, data.cat_cols, s, want_shap="shap" in rankers)
            if "gain" in rankers:
                out["gain"] = gain.reindex(data.cols).values
            if "shap" in rankers:
                out["shap"] = shapv.reindex(data.cols).values
        if "mi" in rankers:
            out["mi"] = score_mi(Xs, ys, data, s).values
        return out

    def eval_fn(tr, va, idx):
        cols = [data.cols[i] for i in idx]
        p = fit_predict_cols(X.iloc[tr], y[tr], X.iloc[va], cols, data, seed)
        return average_precision_score(y[va], p)

    idx, info = sa_agfs_core(len(data.cols), score_fn, eval_fn, y, g, seed, lam, one_se)
    return dict(cols=[data.cols[i] for i in idx], **info)


def select_sa_agfs_dummy(X, y, g, data, seed):
    """Ablation: the same procedure with one-hot dummy columns as units instead of survey questions."""
    pre = build_pre(data.num_cols, data.cat_cols)
    A = pre.fit_transform(X[data.num_cols + data.cat_cols])
    gm = group_map(pre, data.num_cols, data.cat_cols)
    disc = np.array([c in data.cat_cols for c in gm])

    def score_fn(rows, s):
        if HAS_XGB:
            m = make_model(s).fit(A[rows], y[rows])
            gain = np.asarray(m.feature_importances_, float)
            sub = rows[:3000]
            shapv = np.abs(m.get_booster().predict(xgb.DMatrix(A[sub]), pred_contribs=True)[:, :-1]).mean(0)
        else:
            gain = shapv = ExtraTreesClassifier(150, min_samples_leaf=5, random_state=s, n_jobs=-1).fit(
                A[rows], y[rows]).feature_importances_
        mi = mutual_info_classif(A[rows], y[rows], discrete_features=disc, random_state=s, n_neighbors=3)
        return {"gain": gain, "shap": shapv, "mi": mi}

    def eval_fn(tr, va, idx):
        m = make_model(seed).fit(A[tr][:, idx], y[tr])
        return average_precision_score(y[va], m.predict_proba(A[va][:, idx])[:, 1])

    idx, info = sa_agfs_core(A.shape[1], score_fn, eval_fn, y, g, seed, CONFIG["LAMBDA"], True)
    cols = sorted(set(gm[idx]), key=data.cols.index)  # questions touched by the selected dummies
    return dict(cols=cols, dummy_idx=np.sort(idx), pre=pre, n_dummies=len(idx), **info)
