"""Operating point, metrics and the repeated nested cross-validation.

For every outer training fold: (i) each strategy selects questions on (a stratified subsample of) the
outer training data only; (ii) the threshold maximising F2 subject to OOF specificity >= 0.60 is chosen
from inner out-of-fold predictions; (iii) the classifier is refitted on the full outer training data
with the selected questions; (iv) it is evaluated once on the untouched outer test fold.
"""
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)

from .config import CONFIG
from .models import fit_predict_sel
from .resampling import cv_splits, strat_subsample
from .selectors import run_method


def choose_threshold(y, p, min_spec):
    """Threshold on a 0.01-0.99 grid maximising F2 with specificity >= min_spec (fallback: best F2)."""
    best_t, best_f2, fb_t, fb_f2 = None, -1, 0.5, -1
    for t in np.linspace(0.01, 0.99, 99):
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        fn = np.sum(~pred & (y == 1))
        tn = np.sum(~pred & (y == 0))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
        if f2 > fb_f2:
            fb_t, fb_f2 = t, f2
        if spec >= min_spec and f2 > best_f2:
            best_t, best_f2 = t, f2
    return (best_t if best_t is not None else fb_t), best_t is not None


def oof_threshold(X, y, g, w, sel, data, seed, method=None, nested=False):
    """Threshold from OOF predictions of the outer training set.

    Main analysis: every OOF prediction uses the subset ``sel`` selected on the whole outer training set.
    ``nested=True``: the subset is re-selected inside every OOF training part, so no OOF prediction uses a
    subset chosen with its own record.
    """
    r = np.random.default_rng(seed)
    rows = strat_subsample(y, CONFIG["MAX_OOF_ROWS"], r, g) if len(y) > CONFIG["MAX_OOF_ROWS"] else np.arange(len(y))
    Xs, ys = X.iloc[rows].reset_index(drop=True), y[rows]
    gs = None if g is None else g[rows]
    ws = None if w is None else w[rows]
    p = np.zeros(len(ys))
    for f, (tr, va) in enumerate(cv_splits(ys, gs, CONFIG["INNER_FOLDS"], seed)):
        sel_f = sel
        if nested and method not in (None, "NONE"):
            rf = np.random.default_rng(seed + 7 * f)
            fs = tr[strat_subsample(ys[tr], CONFIG["MAX_FS_ROWS"], rf, None if gs is None else gs[tr])] \
                if len(tr) > CONFIG["MAX_FS_ROWS"] else tr
            sel_f = run_method(method, Xs.iloc[fs].reset_index(drop=True), ys[fs],
                               None if gs is None else gs[fs], data, seed + f)
        p[va] = fit_predict_sel(Xs.iloc[tr], ys[tr], Xs.iloc[va], sel_f, data, seed, None if ws is None else ws[tr])
    return choose_threshold(ys, p, CONFIG["MIN_SPECIFICITY"])


def threshold_metrics(y, p, t, prefix):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
    return {f"{prefix}recall": rec, f"{prefix}precision": prec, f"{prefix}specificity": spec,
            f"{prefix}F1": f1, f"{prefix}F2": f2, f"{prefix}MCC": matthews_corrcoef(y, pred),
            f"{prefix}bal_acc": (rec + spec) / 2, f"{prefix}alert_rate": pred.mean(),
            f"{prefix}TP": tp, f"{prefix}FP": fp, f"{prefix}FN": fn, f"{prefix}TN": tn}


def evaluate(y, p, t, w=None):
    """AP (step-wise estimator, not a trapezoidal area), ROC-AUC, Brier and thresholded metrics."""
    out = dict(AP=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p), Brier=brier_score_loss(y, p),
               prevalence=y.mean(), threshold=t)
    if w is not None:  # survey-weighted AP and Brier (check f)
        out.update(AP_w=average_precision_score(y, p, sample_weight=w), Brier_w=brier_score_loss(y, p, sample_weight=w))
    out.update(threshold_metrics(y, p, t, "t_"))
    out.update(threshold_metrics(y, p, 0.5, "d_"))
    return out


def hash_group(v):
    """Non-identifying 10-character SHA-1 hash of a cluster identifier."""
    return hashlib.sha1(str(v).encode()).hexdigest()[:10]


def run_dataset(data, methods, tag="main", outer_groups="default", export_folds=False):
    """Repeated nested CV of the given strategies on one survey.

    outer_groups: 'default' uses data.groups (clusters); an array (e.g. data.region) gives region-grouped
    outer folds (check g). Returns (per-fold results, selections, SA-AGFS curves, fold assignments).
    """
    rows, selections, sa_info, fold_rows = [], {m: [] for m in methods}, [], []
    X, y, G, W = data.X, data.y, data.groups, data.weights
    OG = G if isinstance(outer_groups, str) else np.asarray(outer_groups)
    for rep in range(CONFIG["OUTER_REPEATS"]):
        outer = cv_splits(y, OG, CONFIG["OUTER_FOLDS"], CONFIG["SEED"] + 100 * rep)
        for fold, (tr, te) in enumerate(outer):
            if export_folds:
                hg = [hash_group(v) for v in (OG[te] if OG is not None else te)]
                fold_rows.append(pd.DataFrame(dict(row_id=te, hashed_group=hg, repeat=rep, fold=fold,
                                                   seed=CONFIG["SEED"] + 100 * rep + fold)))
            seed = CONFIG["SEED"] + 100 * rep + fold
            r = np.random.default_rng(seed)
            fs = strat_subsample(y[tr], CONFIG["MAX_FS_ROWS"], r, None if G is None else G[tr]) \
                if len(tr) > CONFIG["MAX_FS_ROWS"] else np.arange(len(tr))
            Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
            gtr = None if G is None else G[tr]
            wtr = W[tr] if (W is not None and CONFIG["USE_SURVEY_WEIGHTS"]) else None
            Xfs, yfs = Xtr.iloc[fs].reset_index(drop=True), ytr[fs]
            gfs = None if gtr is None else gtr[fs]
            k_sa = None
            for m in methods:
                t0 = time.time()
                sel = run_method(m, Xfs, yfs, gfs, data, seed, k_ref=k_sa)
                t_sel = time.time() - t0
                if m == "SA-AGFS":
                    k_sa = sel["k"]
                t, feasible = oof_threshold(Xtr, ytr, gtr, wtr, sel, data, seed)
                p = fit_predict_sel(Xtr, ytr, X.iloc[te], sel, data, seed, wtr)
                res = evaluate(y[te], p, t, None if W is None else W[te])
                if m in CONFIG["NESTED_OOF_METHODS"] and tag == "main":
                    t_n, feas_n = oof_threshold(Xtr, ytr, gtr, wtr, sel, data, seed, method=m, nested=True)
                    res.update(threshold_nested=t_n, threshold_nested_feasible=feas_n)
                    res.update(threshold_metrics(y[te], p, t_n, "n_"))
                res.update(dataset=data.name, method=m, check=tag, repeat=rep, fold=fold, n_train=len(tr),
                           n_test=len(te), n_selected=len(sel["cols"]), k=sel.get("k", len(sel["cols"])),
                           select_time_s=t_sel, threshold_feasible=feasible, n_dummies=sel.get("n_dummies", np.nan),
                           selected="|".join(sel["cols"]), universe="|".join(data.cols))
                rows.append(res)
                selections[m].append(sel["cols"])
                if m == "SA-AGFS":
                    sa_info.append(dict(dataset=data.name, check=tag, repeat=rep, fold=fold, k_grid=sel["k_grid"],
                                        J=sel["J"], phi=sel["phi"], ap=sel["ap"], k=sel["k"]))
            print(f"  [{tag}] {data.name} | repeat {rep + 1} fold {fold + 1} done", flush=True)
    folds_df = pd.concat(fold_rows) if fold_rows else None
    return pd.DataFrame(rows), selections, sa_info, folds_df
