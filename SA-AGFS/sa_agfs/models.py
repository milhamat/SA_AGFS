"""Leakage-controlled preprocessing and the XGBoost classifier.

Preprocessing is always fitted on the training records of the current fit (outer training set,
inner training fold, half-sample or OOF training part) and only applied to the records being
predicted. An answer level unseen in training is encoded as an all-zero dummy vector.
"""
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CONFIG

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:  # fallback only for code testing
    xgb = None
    HAS_XGB = False
    warnings.warn("xgboost not found: using scikit-learn fallback models. "
                  "Install xgboost before producing results for the paper.", RuntimeWarning)


def build_pre(num, cat, scale=False):
    """Median imputation for numeric questions; explicit missing level + one-hot for categorical ones."""
    tr = []
    if num:
        steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
        if scale:
            steps.append(("sc", StandardScaler()))
        tr.append(("num", Pipeline(steps), list(num)))
    if cat:
        tr.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), list(cat)))
    return ColumnTransformer(tr, remainder="drop")


def group_map(pre, num, cat):
    """Source survey question of every transformed (dummy) column."""
    gm = list(num)
    if cat:
        ohe = pre.named_transformers_["cat"].named_steps["ohe"]
        for c, cats in zip(cat, ohe.categories_):
            gm += [c] * len(cats)
    return np.array(gm, dtype=object)


def split_cols(cols, data):
    s = set(cols)
    return [c for c in data.num_cols if c in s], [c for c in data.cat_cols if c in s]


def make_model(seed):
    if HAS_XGB:
        return xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=1,
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                                 eval_metric="aucpr", importance_type="total_gain",
                                 n_jobs=CONFIG["N_JOBS"], random_state=seed, verbosity=0)
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=4, random_state=seed)


def fit_predict_cols(Xtr, ytr, Xte, cols, data, seed, wtr=None):
    """Fit preprocessing + classifier on the selected questions of the training part; predict the test part."""
    num, cat = split_cols(cols, data)
    pre = build_pre(num, cat)
    A = pre.fit_transform(Xtr[num + cat])
    m = make_model(seed)
    m.fit(A, ytr, sample_weight=wtr)
    return m.predict_proba(pre.transform(Xte[num + cat]))[:, 1]


def fit_predict_sel(Xtr, ytr, Xte, sel, data, seed, wtr=None):
    """Fit and predict with a selection returned by ``run_method`` (question- or dummy-level)."""
    if sel.get("dummy_idx") is not None:  # dummy-level selection (ablation)
        pre, idx = sel["pre"], sel["dummy_idx"]
        cols = data.num_cols + data.cat_cols
        A = pre.transform(Xtr[cols])[:, idx]
        m = make_model(seed)
        m.fit(A, ytr, sample_weight=wtr)
        return m.predict_proba(pre.transform(Xte[cols])[:, idx])[:, 1]
    return fit_predict_cols(Xtr, ytr, Xte, sel["cols"], data, seed, wtr)
