"""Check that the package loader with ``datasets_config.py`` reproduces the data of the reported run.

For every survey whose file is present, the survey is loaded twice:
  1. with the loader of the reported run (``revision/revision_run.py``: ``load_bdhs``, ``load_mics``, ``load_ssgi``);
  2. with ``sa_agfs.data.load_survey`` and the settings in ``datasets_config.py``;
and the candidate questions (values, order, categorical/numeric split), outcome, clusters, weights, regions
and record-flow counts are compared. Run from the SA-AGFS folder:

    python revision/check_config_equivalence.py
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import datasets_config  # noqa: E402
from sa_agfs.data import load_survey  # noqa: E402

spec = importlib.util.spec_from_file_location("revision_run", os.path.join(ROOT, "revision", "revision_run.py"))
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)

LOADERS = {"BDHS 2017-18": rr.load_bdhs, "MICS 2022": rr.load_mics, "SSGI 2024": rr.load_ssgi}


def same_array(a, b, name, errors, numeric=False):
    if a is None or b is None:
        if (a is None) != (b is None):
            errors.append(f"{name}: one of the two is missing")
        return
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        errors.append(f"{name}: shape {a.shape} vs {b.shape}")
    elif numeric and not np.allclose(a.astype(float), b.astype(float), equal_nan=True):
        errors.append(f"{name}: values differ")
    elif not numeric and not (pd.Series(a).astype(str).values == pd.Series(b).astype(str).values).all():
        errors.append(f"{name}: values differ")


def compare(name, cfg):
    run, pkg = LOADERS[name](cfg["path"]), load_survey(name, cfg)
    errors = []
    if run.cols != pkg.cols:
        errors.append(f"question order: {run.cols} vs {pkg.cols}")
    if sorted(run.cat_cols) != sorted(pkg.cat_cols):
        errors.append(f"categorical: {sorted(set(run.cat_cols) ^ set(pkg.cat_cols))} differ")
    if list(run.num_cols) != list(pkg.num_cols):
        errors.append(f"numeric: {run.num_cols} vs {pkg.num_cols}")
    try:
        pd.testing.assert_frame_equal(run.X.reset_index(drop=True), pkg.X.reset_index(drop=True),
                                      check_dtype=False)
    except AssertionError as e:
        errors.append(f"candidate values: {str(e).splitlines()[0]}")
    same_array(run.y, pkg.y, "outcome", errors, numeric=True)
    same_array(run.groups, pkg.groups, "clusters", errors)
    same_array(run.weights, pkg.weights, "weights", errors, numeric=True)
    same_array(run.region, pkg.region, "regions", errors)
    for k in ("raw_records", "analysis_n", "positives", "negatives", "clusters", "no_outcome_recorded",
              "special_codes_9996_9999", "answer_not_1_or_2"):
        if k in run.flow and run.flow.get(k) != pkg.flow.get(k):
            errors.append(f"flow {k}: {run.flow.get(k)} vs {pkg.flow.get(k)}")
    return run, errors


def main():
    status = 0
    for name, cfg in datasets_config.DATASETS.items():
        if not os.path.exists(cfg["path"]):
            print(f"{name}: {cfg['path']} not found, skipped")
            continue
        run, errors = compare(name, cfg)
        if errors:
            status = 1
            print(f"{name}: DIFFERENT")
            for e in errors:
                print("   -", e)
        else:
            print(f"{name}: identical (n = {len(run.y)}, positives = {int(run.y.sum())}, d = {len(run.cols)}, "
                  f"categorical = {len(run.cat_cols)}, clusters = "
                  f"{None if run.groups is None else len(set(run.groups))})")
    return status


if __name__ == "__main__":
    sys.exit(main())
