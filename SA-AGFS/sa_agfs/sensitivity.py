"""Sensitivity analyses (Section 4.6 / 5.7, Table 10, Supplementary Table S4).

Every check reruns NONE and/or SA-AGFS on the same outer folds and seeds as the main benchmark.

| Check | What changes                                                                    | Surveys        |
|-------|---------------------------------------------------------------------------------|----------------|
| a     | AP(k) evaluated with frequency-based subsets formed inside each inner fold       | all            |
| b     | half-samples and subsamples drawn by cluster                                    | DHS, SSGI      |
| d     | retained maternal and birth measurements removed (``drop_measures``)            | DHS, SSGI      |
| e     | fields overlapping the KRS designation criteria removed (``designation_fields``) | SSGI           |
| f     | survey-weighted training and evaluation                                         | with weights   |
| g     | region-grouped outer folds (province)                                           | with region    |
| lam   | lambda in {0, 0.1, 0.3, 0.5, 0.7}; MICS grid extended to k = d - 1              | all            |
"""
import pandas as pd

from .config import LAMBDAS, SENSITIVITY_CHECKS, override
from .data import drop_columns
from .evaluation import run_dataset


def run_sensitivity(surveys, checks=SENSITIVITY_CHECKS, lambdas=LAMBDAS):
    """Run the selected checks on every survey; returns the per-fold results of all checks."""
    sens = []
    for data in surveys:
        if "a" in checks:
            with override(CONSISTENT_INNER=True):
                sens.append(run_dataset(data, ["SA-AGFS"], tag="a_consistent_inner")[0])
        if "b" in checks and data.groups is not None:
            with override(GROUP_AWARE_SUBSAMPLE=True):
                sens.append(run_dataset(data, ["SA-AGFS"], tag="b_cluster_subsamples")[0])
        if "d" in checks and data.cfg.get("drop_measures"):
            sens.append(run_dataset(drop_columns(data, data.cfg["drop_measures"]), ["NONE", "SA-AGFS"],
                                    tag="d_no_measures")[0])
        if "e" in checks and data.cfg.get("designation_fields"):
            sens.append(run_dataset(drop_columns(data, data.cfg["designation_fields"]), ["NONE", "SA-AGFS"],
                                    tag="e_no_designation_fields")[0])
        if "f" in checks and data.weights is not None:
            with override(USE_SURVEY_WEIGHTS=True):
                sens.append(run_dataset(data, ["NONE", "SA-AGFS"], tag="f_weighted")[0])
        if "g" in checks and data.region is not None:
            sens.append(run_dataset(data, ["NONE", "SA-AGFS"], tag="g_region_folds", outer_groups=data.region)[0])
        if "lam" in checks:
            for lam in lambdas:
                with override(LAMBDA=lam):
                    sens.append(run_dataset(data, ["SA-AGFS"], tag=f"lambda_{lam}")[0])
            if data.name.startswith("MICS"):
                with override(K_EXTEND=True):
                    sens.append(run_dataset(data, ["SA-AGFS"], tag="grid_to_d_minus_1")[0])
    return pd.concat(sens, ignore_index=True) if sens else pd.DataFrame()
