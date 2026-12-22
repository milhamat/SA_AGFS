"""Write the outer-fold assignment of every analysed record, with hashed cluster identifiers.

Run from the folder that holds revision_run.py and the survey files:

    python export_folds.py

Output: rev_outputs2/folds/folds_<survey>.csv with one row per analysed record:
    row            position of the record in the analysed sample (0-based, file order after exclusions)
    source_row     row position of the record in the original survey file (0-based)
    cluster_hash   first 16 hex digits of SHA-256("SA-AGFS|<survey>|<cluster id>"); empty for MICS
    main_r1..r3    outer test fold (1-5) of the main analysis in repeats 1-3
    region_r1..r3  outer test fold (1-5) of the region-grouped check (g) in repeats 1-3
The folds are produced by the same function and seeds as the analysis (revision_run.fold_setup), so they can be
compared with the n_test values stored in the task files.
"""
import glob
import hashlib
import os
import pickle
import sys

import numpy as np
import pandas as pd

import revision_run as R


def hashed(survey, g):
    return [hashlib.sha256(f"SA-AGFS|{survey}|{v}".encode()).hexdigest()[:16] for v in g]


def assign(data, outer_groups):
    n = len(data.y)
    out = {}
    for rep in range(R.cfg()["OUTER_REPEATS"]):
        col = np.zeros(n, dtype=int)
        for fold in range(R.cfg()["OUTER_FOLDS"]):
            tr, te, _, _ = R.fold_setup(data, rep, fold, outer_groups)
            col[te] = fold + 1
        out[f"r{rep + 1}"] = col
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.join(here, "rev_outputs2", "folds")
    os.makedirs(dest, exist_ok=True)
    surveys = [("BDHS", lambda: R.load_bdhs(os.path.join(here, "Bangladesh 2017-18", "BDKR7RDT", "BDKR7RFL.DTA"))),
               ("MICS", lambda: R.load_mics(os.path.join(here, "final_data_mics_thai22.csv"))),
               ("SSGI", lambda: R.load_ssgi(os.path.join(here, "SSGI24.csv")))]
    for key, loader in surveys:
        data = loader()
        df = pd.DataFrame({"row": np.arange(len(data.y)), "source_row": np.asarray(data.X.index)})
        df["cluster_hash"] = "" if data.groups is None else hashed(key, data.groups)
        for name, og in (("main", None), ("region", data.region)):
            for r, col in assign(data, og).items():
                df[f"{name}_{r}"] = col
        # check against the test-set sizes stored by the analysis run
        name = data.name.replace(" ", "_")
        ok = True
        for col, tag in (("main", "main"), ("region", "g_region_folds")):
            for r in range(R.cfg()["OUTER_REPEATS"]):
                for f in range(R.cfg()["OUTER_FOLDS"]):
                    p = os.path.join(here, "rev_outputs2", "tasks", f"{name}__{tag}__r{r + 1}_f{f + 1}.pkl")
                    if not os.path.exists(p):
                        continue
                    n_test = pickle.load(open(p, "rb"))["rows"][0]["n_test"]
                    ok &= int((df[f"{col}_r{r + 1}"] == f + 1).sum()) == int(n_test)
        print(f"{key}: fold sizes match the analysis run: {ok}")
        path = os.path.join(dest, f"folds_{key}.csv")
        df.to_csv(path, index=False)
        sizes = df.groupby("main_r1").size().tolist()
        print(f"{key}: {len(df)} records written to {path}; main repeat-1 test-fold sizes {sizes}")
    print("FOLDS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
