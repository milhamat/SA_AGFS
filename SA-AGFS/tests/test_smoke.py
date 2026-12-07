"""Quick checks of the pipeline on synthetic data. Run with ``pytest -q`` from the repository root."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sa_agfs.config import override, use_demo_settings  # noqa: E402
from sa_agfs.data import drop_columns, make_synthetic  # noqa: E402
from sa_agfs.evaluation import choose_threshold, run_dataset  # noqa: E402
from sa_agfs.resampling import k_grid, strat_subsample  # noqa: E402
from sa_agfs.stability import mean_jaccard, nogueira_stability  # noqa: E402
from sa_agfs.statistics import corrected_ci, holm  # noqa: E402

FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def test_size_grids_match_paper():
    assert k_grid(31, FRACS) == [3, 6, 9, 12, 16, 19, 22, 25, 28]   # DHS
    assert k_grid(19, FRACS) == [2, 4, 6, 8, 10, 11, 13, 15, 17]    # MICS
    assert k_grid(24, FRACS) == [2, 5, 7, 10, 12, 14, 17, 19, 22]   # SSGI


def test_stability_measures():
    same = np.array([[1, 1, 0, 0]] * 5)
    assert np.isclose(nogueira_stability(same), 1.0)
    assert np.isclose(mean_jaccard([{"a", "b"}, {"a", "b"}]), 1.0)
    assert np.isclose(mean_jaccard([{"a"}, {"b"}]), 0.0)


def test_statistics():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    lo, hi = corrected_ci([0.5, 0.6, 0.55, 0.52], [0.5, 0.58, 0.56, 0.5], n_train=800, n_test=200)
    assert lo < hi


def test_subsample_is_stratified():
    y = np.array([0] * 900 + [1] * 100)
    idx = strat_subsample(y, 0.5, np.random.default_rng(0))
    assert len(idx) == 500 and y[idx].sum() == 50


def test_threshold_respects_specificity_floor():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.3, 2000)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 2000), 0, 1)
    t, feasible = choose_threshold(y, p, 0.60)
    spec = np.mean(p[y == 0] < t)
    assert feasible and spec >= 0.60


def test_pipeline_runs_end_to_end():
    use_demo_settings()
    data = make_synthetic("TEST", 400, 8, 0.3, 3, seed=0)
    with override(OUTER_REPEATS=1, OUTER_FOLDS=2, B_SUBSAMPLES=3, INNER_FOLDS=2, CPSS_PAIRS=2):
        df, sels, info, folds = run_dataset(data, ["NONE", "XGB-Adaptive", "CPSS-Group", "SA-AGFS"],
                                            export_folds=True)
    assert set(df.method) == {"NONE", "XGB-Adaptive", "CPSS-Group", "SA-AGFS"}
    assert df.AP.between(0, 1).all() and len(folds) == 400
    assert all(set(s) <= set(data.cols) for s in sels["SA-AGFS"])
    assert info and all(i["k"] in i["k_grid"] for i in info)
    reduced = drop_columns(data, data.cfg["designation_fields"])
    assert len(reduced.cols) == len(data.cols) - len(data.cfg["designation_fields"])
