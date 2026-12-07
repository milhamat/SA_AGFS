"""Selection-stability measures."""
import itertools

import numpy as np


def nogueira_stability(Z):
    """Nogueira et al. (2018) stability of M selected subsets over d variables (binary M x d matrix)."""
    Z = np.asarray(Z, dtype=float)
    M, d = Z.shape
    if M < 2:
        return np.nan
    pf = Z.mean(0)
    s2 = M / (M - 1) * pf * (1 - pf)
    kbar = Z.sum(1).mean()
    denom = (kbar / d) * (1 - kbar / d)
    return np.nan if denom <= 0 else 1 - s2.mean() / denom


def mean_jaccard(sets):
    """Mean pairwise Jaccard similarity of selected subsets."""
    sets = [set(s) for s in sets]
    vals = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if len(a | b) > 0]
    return float(np.mean(vals)) if vals else np.nan


def stability_from_strings(selected, universe):
    """Nogueira stability from '|'-joined selections over a '|'-joined universe of candidate questions."""
    cols = universe.split("|")
    Z = np.array([[c in s.split("|") for c in cols] for s in selected], dtype=float)
    return nogueira_stability(Z)
