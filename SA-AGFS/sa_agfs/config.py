"""Experiment settings (Section 4 of the paper) and the lists of compared strategies.

All modules read the shared ``CONFIG`` dictionary at call time, so a value changed with
``override()`` or ``use_demo_settings()`` applies everywhere.
"""
from contextlib import contextmanager

CONFIG = dict(
    SEED=2026,
    OUTER_FOLDS=5,            # outer stratified (group) K-fold
    OUTER_REPEATS=3,          # repetitions with different shuffles -> 15 outer test folds
    INNER_FOLDS=3,            # inner CV for subset-size selection and OOF thresholds
    B_SUBSAMPLES=20,          # SA-AGFS: half-samples for the stability estimate
    SUBSAMPLE_FRAC=0.5,
    K_GRID_FRAC=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],  # candidate subset sizes (fraction of d)
    LAMBDA=0.30,              # weight of the stability term in J(k)
    MIN_SPECIFICITY=0.60,     # operating-point constraint on OOF specificity
    MAX_FS_ROWS=30000,        # stratified subsample used by every selection stage (SSGI only)
    MAX_OOF_ROWS=60000,       # stratified subsample used for the OOF threshold (SSGI only)
    RFE_STEP=0.10,            # fraction of remaining questions removed per RFE step
    BORUTA_ITER=20,
    N_JOBS=-1,
    USE_SURVEY_WEIGHTS=False,  # pass survey weights to the classifier (check f)
    OUT_DIR="outputs",
    # revision v2
    GROUP_AWARE_SUBSAMPLE=False,  # half-samples and subsamples drawn by cluster (check b)
    CONSISTENT_INNER=False,       # size evaluation with frequency-based subsets in each inner fold (check a)
    B_INNER=10,                   # half-samples per inner training fold when CONSISTENT_INNER is on
    NESTED_OOF_METHODS=["NONE", "SA-AGFS"],  # strategies that also get nested-OOF thresholds
    CPSS_PAIRS=20, CPSS_TAU=0.75, CPSS_Q_FRAC=0.5,  # complementary pairs stability selection
    K_EXTEND=False,               # add k = d - 1 to the size grid (MICS grid sensitivity)
    NI_MARGIN=0.01,               # non-inferiority margin in AP
)

# Small settings for the synthetic demo (code check only; the numbers have no meaning).
DEMO_SETTINGS = dict(OUTER_FOLDS=3, OUTER_REPEATS=1, INNER_FOLDS=2, B_SUBSAMPLES=6, BORUTA_ITER=6,
                     RFE_STEP=0.25, MAX_FS_ROWS=4000, MAX_OOF_ROWS=6000, B_INNER=3, CPSS_PAIRS=4)

# Strategies of the submitted benchmark (used for the descriptive Friedman/Nemenyi analysis).
METHODS_ORIG = ["NONE", "MI", "CHI2", "mRMR", "RFE-XGB", "L1-LR", "RF-PI",
                "XGB-Fixed", "XGB-Adaptive", "Boruta", "SHAP-TopK", "SA-AGFS"]
# Full benchmark: the twelve strategies plus two stability-based comparators.
METHODS = METHODS_ORIG[:-1] + ["CPSS-Group", "Consensus-TopK", "SA-AGFS"]
ABLATIONS = ["SA-AGFS (lambda=0)", "SA-AGFS (single ranker)", "SA-AGFS (no 1-SE)",
             "SA-AGFS (dummy-level)", "SA-AGFS (dummy-matched)"]

SENSITIVITY_CHECKS = ("a", "b", "d", "e", "f", "g", "lam")
LAMBDAS = [0.0, 0.1, 0.3, 0.5, 0.7]
DEMO_LAMBDAS = [0.0, 0.5]


def use_demo_settings():
    """Switch CONFIG to the small demo settings."""
    CONFIG.update(DEMO_SETTINGS)


@contextmanager
def override(**kw):
    """Temporarily change CONFIG values, e.g. ``with override(LAMBDA=0.5): ...``."""
    old = {k: CONFIG.get(k) for k in kw}
    CONFIG.update(kw)
    try:
        yield
    finally:
        CONFIG.update(old)
