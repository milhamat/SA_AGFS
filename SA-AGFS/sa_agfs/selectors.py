"""Compared feature-selection strategies and the dispatcher ``run_method``.

* Top-k strategies (MI, CHI2, mRMR, RFE-XGB, RF-PI, XGB-Adaptive, SHAP-TopK, Consensus-TopK): the
  ranking is recomputed in every inner training fold and k is chosen by mean inner-CV AP on the
  common size grid.
* Self-sizing strategies: L1-LR (non-zero coefficients), XGB-Fixed (gain >= mean gain), group-level
  Boruta (one shadow per question, binomial test) and CPSS-Group (complementary pairs stability
  selection).
* SA-AGFS and its ablations (see ``core.py``).
"""
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score

from .config import CONFIG
from .core import select_sa_agfs, select_sa_agfs_dummy
from .models import HAS_XGB, build_pre, fit_predict_cols, group_map, make_model, xgb
from .rankers import RANKERS, consensus_rank, score_gain, tree_scores
from .resampling import cv_splits, k_grid, strat_subsample

SK_VERSION = tuple(int(v) for v in sklearn.__version__.split(".")[:2])


def select_topk_inner_cv(X, y, g, data, seed, rank_fn):
    ks = k_grid(len(data.cols), CONFIG["K_GRID_FRAC"])
    folds = cv_splits(y, g, CONFIG["INNER_FOLDS"], seed)
    ap = np.zeros((len(folds), len(ks)))
    for f, (tr, va) in enumerate(folds):
        sc = rank_fn(X.iloc[tr], y[tr], data, seed).reindex(data.cols).values
        order = np.argsort(-sc, kind="stable")
        for j, k in enumerate(ks):
            cols = [data.cols[i] for i in order[:k]]
            p = fit_predict_cols(X.iloc[tr], y[tr], X.iloc[va], cols, data, seed)
            ap[f, j] = average_precision_score(y[va], p)
    kbest = ks[int(np.argmax(ap.mean(0)))]
    sc = rank_fn(X, y, data, seed).reindex(data.cols).values
    order = np.argsort(-sc, kind="stable")
    return dict(cols=[data.cols[i] for i in order[:kbest]], k=kbest)


def select_l1(X, y, g, data, seed):
    """L1 logistic regression (12 C values from 0.001 to 10, internal 3-fold AP, balanced classes);
    a question is kept if any of its columns has a non-zero coefficient."""
    pre = build_pre(data.num_cols, data.cat_cols, scale=True)
    A = pre.fit_transform(X[data.num_cols + data.cat_cols])
    gm = group_map(pre, data.num_cols, data.cat_cols)
    Cs = np.logspace(-3, 1, 12)
    if SK_VERSION >= (1, 8):
        clf = LogisticRegressionCV(Cs=Cs, l1_ratios=(1.0,), solver="saga", scoring="average_precision", cv=3,
                                   class_weight="balanced", max_iter=3000, random_state=seed)
    else:  # the version used for the paper (scikit-learn 1.6.1)
        clf = LogisticRegressionCV(Cs=Cs, penalty="l1", solver="liblinear", scoring="average_precision", cv=3,
                                   class_weight="balanced", max_iter=3000, random_state=seed)
    clf.fit(A, y)
    agg = pd.Series(np.abs(clf.coef_.ravel())).groupby(gm).sum().reindex(data.cols).fillna(0)
    cols = [c for c in data.cols if agg[c] > 1e-8] or [agg.idxmax()]
    return dict(cols=cols, k=len(cols))


def select_xgb_fixed(X, y, g, data, seed):
    """XGB-Fixed (E6 rule of the reference pipeline): questions with gain >= mean gain."""
    gain = score_gain(X, y, data, seed)
    cols = [c for c in data.cols if gain[c] >= gain.mean()]
    return dict(cols=cols, k=len(cols))


def select_boruta(X, y, g, data, seed, alpha=0.05):
    """Group-level Boruta (Kursa & Rudnicki 2010): one shuffled shadow per question, summed XGBoost gain,
    fixed number of iterations, one-sided binomial test at alpha / d; no tentative class."""
    r = np.random.default_rng(seed)
    hits = pd.Series(0, index=data.cols)
    n_iter = CONFIG["BORUTA_ITER"]
    for it in range(n_iter):
        sh = X[data.cols].apply(lambda s: s.sample(frac=1.0, random_state=int(r.integers(1e9))).values)
        sh.columns = ["shadow__" + c for c in data.cols]
        XX = pd.concat([X[data.cols].reset_index(drop=True), sh.reset_index(drop=True)], axis=1)
        num = data.num_cols + ["shadow__" + c for c in data.num_cols]
        cat = data.cat_cols + ["shadow__" + c for c in data.cat_cols]
        gain = tree_scores(XX, y, num, cat, seed + it, want_shap=False)[0]
        thr = gain[[c for c in gain.index if c.startswith("shadow__")]].max()
        hits += (gain.reindex(data.cols) > thr).astype(int)
    p = stats.binom.sf(hits - 1, n_iter, 0.5)
    conf = [c for c, pv in zip(data.cols, p) if pv < alpha / len(data.cols)]
    cols = conf or list(hits.sort_values(ascending=False).index[:2])
    return dict(cols=cols, k=len(cols))


def select_cpss(X, y, g, data, seed):
    """Complementary pairs stability selection (Shah & Samworth 2013) on source questions: top-q summed
    gain on each half, keep questions selected in at least tau of the 2B halves."""
    r = np.random.default_rng(seed)
    d = len(data.cols)
    q = max(1, int(round(CONFIG["CPSS_Q_FRAC"] * d)))
    hits = pd.Series(0.0, index=data.cols)
    n_halves = 0
    for b in range(CONFIG["CPSS_PAIRS"]):
        a = strat_subsample(y, 0.5, r, g)
        rest = np.setdiff1d(np.arange(len(y)), a)
        for rows in (a, rest):
            gain = score_gain(X.iloc[rows], y[rows], data, seed + b).reindex(data.cols)
            hits[gain.sort_values(ascending=False, kind="stable").index[:q]] += 1
            n_halves += 1
    freq = hits / n_halves
    cols = [c for c in data.cols if freq[c] >= CONFIG["CPSS_TAU"]] or [freq.idxmax()]
    return dict(cols=cols, k=len(cols), q=q, pfer_bound=q ** 2 / ((2 * CONFIG["CPSS_TAU"] - 1) * d))


def select_dummy_matched(X, y, g, data, seed, k_groups):
    """Ablation: consensus ranking of one-hot dummies, truncated where it first touches ``k_groups``
    source questions (matched group budget)."""
    pre = build_pre(data.num_cols, data.cat_cols)
    A = pre.fit_transform(X[data.num_cols + data.cat_cols])
    gm = group_map(pre, data.num_cols, data.cat_cols)
    disc = np.array([c in data.cat_cols for c in gm])
    if HAS_XGB:
        m = make_model(seed).fit(A, y)
        gain = np.asarray(m.feature_importances_, float)
        idx = np.random.default_rng(seed).choice(len(y), size=min(3000, len(y)), replace=False)
        shapv = np.abs(m.get_booster().predict(xgb.DMatrix(A[idx]), pred_contribs=True)[:, :-1]).mean(0)
    else:
        gain = shapv = ExtraTreesClassifier(150, min_samples_leaf=5, random_state=seed,
                                            n_jobs=-1).fit(A, y).feature_importances_
    mi = mutual_info_classif(A, y, discrete_features=disc, random_state=seed, n_neighbors=3)
    order = np.argsort(consensus_rank({"gain": gain, "shap": shapv, "mi": mi}), kind="stable")
    k_groups = min(k_groups, len(set(gm)))
    # keep the dummies ranked before the point where the k-th question is first touched
    first_k = next(n for n in range(1, len(order) + 1) if len(set(gm[order[:n]])) == k_groups)
    idx_sel = np.sort(order[:first_k])
    cols = sorted(set(gm[idx_sel]), key=data.cols.index)
    return dict(cols=cols, dummy_idx=idx_sel, pre=pre, n_dummies=len(idx_sel), k=len(cols))


def run_method(name, X, y, g, data, seed, k_ref=None):
    """Run one strategy on the selection data and return ``dict(cols=[...], k=..., ...)``."""
    if name == "NONE":
        return dict(cols=list(data.cols), k=len(data.cols))
    if name in RANKERS:
        return select_topk_inner_cv(X, y, g, data, seed, RANKERS[name])
    if name == "L1-LR":
        return select_l1(X, y, g, data, seed)
    if name == "XGB-Fixed":
        return select_xgb_fixed(X, y, g, data, seed)
    if name == "Boruta":
        return select_boruta(X, y, g, data, seed)
    if name == "SA-AGFS":
        return select_sa_agfs(X, y, g, data, seed)
    if name == "SA-AGFS (lambda=0)":
        return select_sa_agfs(X, y, g, data, seed, lam=0.0)
    if name == "SA-AGFS (single ranker)":
        return select_sa_agfs(X, y, g, data, seed, rankers=("gain",))
    if name == "SA-AGFS (no 1-SE)":
        return select_sa_agfs(X, y, g, data, seed, one_se=False)
    if name == "SA-AGFS (dummy-level)":
        return select_sa_agfs_dummy(X, y, g, data, seed)
    if name == "CPSS-Group":
        return select_cpss(X, y, g, data, seed)
    if name == "SA-AGFS (dummy-matched)":
        k_ref = k_ref if k_ref is not None else select_sa_agfs(X, y, g, data, seed)["k"]
        return select_dummy_matched(X, y, g, data, seed, k_ref)
    raise ValueError(f"Unknown strategy: {name}")
