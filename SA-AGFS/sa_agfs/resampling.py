"""Cross-validation splits, stratified (optionally cluster-aware) subsamples and the size grid."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CONFIG


def cv_splits(y, groups, n_splits, seed):
    """Stratified group K-fold when cluster ids are given (DHS, SSGI), stratified K-fold otherwise (MICS)."""
    idx = np.zeros(len(y))
    if groups is not None:
        return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(idx, y, groups))
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(idx, y))


def strat_subsample(y, n_or_frac, rng, groups=None):
    """Stratified subsample without replacement; returns sorted row indices.

    ``n_or_frac`` <= 1 is a fraction, larger values a number of records. With
    ``CONFIG['GROUP_AWARE_SUBSAMPLE']`` and cluster ids given, whole clusters are drawn within
    strata of cluster prevalence (check b).
    """
    n = len(y)
    m = int(round(n_or_frac * n)) if n_or_frac <= 1 else int(min(n_or_frac, n))
    if m >= n:
        return np.arange(n)
    if groups is not None and CONFIG.get("GROUP_AWARE_SUBSAMPLE"):
        g = pd.Series(np.asarray(groups))
        prev = pd.Series(y).groupby(g.values).mean()
        size = g.value_counts()
        strata = pd.qcut(prev.rank(method="first"), q=min(5, len(prev)), labels=False)
        frac = m / n
        chosen = []
        for s_ in np.unique(strata):
            cl = prev.index[(strata == s_).values].values
            cl = rng.permutation(cl)
            target, acc = frac * size[cl].sum(), 0
            for c in cl:
                if acc >= target:
                    break
                chosen.append(c)
                acc += size[c]
        return np.sort(np.where(g.isin(chosen).values)[0])
    out = []
    for c in (0, 1):
        ic = np.where(y == c)[0]
        k = max(1, int(round(m * len(ic) / n)))
        out.append(rng.choice(ic, size=min(k, len(ic)), replace=False))
    return np.sort(np.concatenate(out))


def k_grid(d, fracs):
    """Integer size grid: round(f * d) with round half to even, clipped to [2, d - 1], duplicates removed.

    d = 30 (BDHS) -> [3, 6, 9, 12, 15, 18, 21, 24, 27]; d = 19 (MICS) -> [2, 4, 6, 8, 10, 11, 13, 15, 17];
    d = 24 (SSGI) -> [2, 5, 7, 10, 12, 14, 17, 19, 22].
    """
    ks = {int(min(d - 1, max(2, round(f * d)))) for f in fracs}  # Python round = round half to even
    if CONFIG.get("K_EXTEND"):
        ks.add(d - 1)
    ks = sorted(ks)
    return [k for k in ks if 1 <= k < d] or [max(1, d - 1)]
