"""Experiments for the revised manuscript (IJIES paper 20268053).

* BDHS 2017-18 (replaces the file previously labelled "DHS 2017"): full benchmark of all strategies,
  ablations, nested-OOF thresholds and every sensitivity check.
* MICS 2022 and SSGI 2024: every strategy is run again with this code, so that all comparisons come from
  one run, together with the new comparators (CPSS-Group, Consensus-TopK, dummy-level matched budget),
  nested-OOF thresholds and the sensitivity checks. NONE and SA-AGFS are checked against the submitted run.
* One XGBoost thread per process, as in the submitted run (CONFIG is read live inside every worker).

Run from the folder that holds the data files:   python revision_run.py
Every task is saved as soon as it ends (rev_outputs/tasks), so the script can be stopped and restarted.
"""
import argparse
import json
import math
import os
import platform
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "SA-AGFS"))
os.environ["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "SA-AGFS"), os.environ.get("PYTHONPATH", "")])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sa_agfs.config import METHODS, override  # noqa: E402


def cfg():
    """The live CONFIG dict of the sa_agfs package (also inside worker processes)."""
    import sa_agfs.config as _m
    return _m.CONFIG
from sa_agfs.data import SurveyData, drop_columns  # noqa: E402
from sa_agfs.evaluation import evaluate, oof_threshold, threshold_metrics  # noqa: E402
from sa_agfs.models import HAS_XGB, fit_predict_cols, fit_predict_sel  # noqa: E402
from sa_agfs.rankers import consensus_rank, score_mi, tree_scores  # noqa: E402
from sa_agfs.resampling import cv_splits, k_grid, strat_subsample  # noqa: E402
from sa_agfs.selectors import run_method, select_dummy_matched  # noqa: E402
from sa_agfs.core import frequency_orders  # noqa: E402
from sa_agfs.stability import nogueira_stability  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

OUT = os.path.join(HERE, "rev_outputs2")
TASKS = os.path.join(OUT, "tasks")
LAMBDAS = [0.0, 0.1, 0.3, 0.5, 0.7]

# ----------------------------------------------------------------------------------------------- data
BDHS_FEATURES = ["m19", "h11", "b4", "h22", "h3", "h31", "h2", "h4", "h5", "h6", "h7", "h8", "h9", "m15", "h34",
                 "m4", "m5", "v024", "v025", "v101", "v106", "v113", "v116", "v136", "v137", "v161", "v190",
                 "v191", "v437", "v438"]          # M18 (size at birth) was not collected in BDHS 2017-18
MICS_FEATURES = ["UB2", "HL4", "UB9", "BD2", "BD3", "BD4", "BD9", "BD7A", "BD7D", "BD7E", "IM11", "melevel",
                 "windex5", "HH6", "HH7", "HH7A", "DDS", "MDD", "NutritionSupport"]
SSGI_FEATURES = ["P902", "P915DK3", "P915GK3", "P1503", "P915FK3", "P910", "P409_ayah", "P410_ayah", "P410_IBU",
                 "P409_IBU", "P903", "P901", "P915EK2", "P914", "P913", "P801", "P807", "P804", "P202", "P203",
                 "P501", "P509", "P602", "P605"]


def heuristic_categorical(X, extra=()):
    """Questions with at most 12 distinct codes are categorical (as in the paper run), plus nominal ones."""
    return [c for c in X.columns if X[c].nunique(dropna=True) <= 12 or c in extra]


def load_bdhs(path):
    d = pd.read_stata(path, convert_categoricals=False)
    hw = pd.to_numeric(d["hw70"], errors="coerce")
    flow = dict(dataset="BDHS 2017-18", raw_records=len(d), no_outcome_recorded=int(hw.isna().sum()),
                special_codes_9996_9999=int((hw >= 9996).sum()))
    d = d[hw.notna() & (hw < 9996)].copy()
    y = (pd.to_numeric(d["hw70"]) < -200).astype(int).values
    X = d[BDHS_FEATURES].copy()
    X["m19"] = X["m19"].where(X["m19"] < 9996)            # 9996 not weighed, 9998 don't know
    for c in ("v437", "v438"):
        X[c] = X[c].where(X[c] < 9994)                    # 9994-9999 not present / refused / other
    X.columns = [c.upper() for c in X.columns]
    cat = heuristic_categorical(X, extra=("V113", "V116", "M15", "V161"))
    w = pd.to_numeric(d["v005"]).values
    flow.update(analysis_n=len(d), positives=int(y.sum()), negatives=int((1 - y).sum()),
                clusters=int(d["v001"].nunique()))
    cfg = dict(drop_measures=["V437", "V438", "M19"], designation_fields=[])
    return SurveyData("BDHS 2017-18", X, y, groups=d["v001"].values, weights=w / w.mean(), cat_cols=cat,
                      outcome="Child HAZ < -2 (HW70 < -200)", region=d["v024"].values, flow=flow, cfg=cfg)


def load_mics(path):
    d = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    y = (pd.to_numeric(d["stunting"]) == 1).astype(int).values
    X = d[MICS_FEATURES].copy()
    cat = heuristic_categorical(X)
    flow = dict(dataset="MICS 2022", raw_records=len(d), analysis_n=len(d), positives=int(y.sum()),
                negatives=int((1 - y).sum()))
    return SurveyData("MICS 2022", X, y, groups=None, weights=None, cat_cols=cat,
                      outcome="Child HAZ < -2 (column stunting = 1)", region=d["HH7A"].values, flow=flow,
                      cfg=dict(drop_measures=[], designation_fields=[]))


def load_ssgi(path):
    d = pd.read_csv(path, sep=";", decimal=",", low_memory=False, encoding="utf-8-sig")
    d.columns = [str(c).strip() for c in d.columns]
    v = pd.to_numeric(d["P1202A"], errors="coerce")
    flow = dict(dataset="SSGI 2024", raw_records=len(d), answer_not_1_or_2=int((~v.isin([1, 2])).sum()))
    d = d[v.isin([1, 2])].copy()
    y = (pd.to_numeric(d["P1202A"]) == 1).astype(int).values
    X = d[SSGI_FEATURES].copy()
    cat = heuristic_categorical(X)
    w = pd.to_numeric(d["w_ind_final"], errors="coerce").values
    flow.update(analysis_n=len(d), positives=int(y.sum()), negatives=int((1 - y).sum()),
                clusters=int(d["PSU"].nunique()))
    cfg = dict(drop_measures=["P1503", "P915FK3", "P915GK3"],
               designation_fields=["P501", "P509", "P901", "P902", "P903"])
    return SurveyData("SSGI 2024", X, y, groups=d["PSU"].values, weights=w / np.nanmean(w), cat_cols=cat,
                      outcome="Family stunting-risk status (P1202A = 1)", region=d["P101"].values, flow=flow,
                      cfg=cfg)


# ------------------------------------------------------------------------------- cached SA-AGFS state
def sa_state(X, y, g, data, seed, rankers=("gain", "shap", "mi")):
    """The lambda-independent part of SA-AGFS (identical computations and random streams to core.py)."""
    def score_fn(rows, s):
        Xs, ys = X.iloc[rows], y[rows]
        out = {}
        if "gain" in rankers or "shap" in rankers:
            gain, shapv = tree_scores(Xs, ys, data.num_cols, data.cat_cols, s, want_shap="shap" in rankers)
            if "gain" in rankers:
                out["gain"] = gain.reindex(data.cols).values
            if "shap" in rankers:
                out["shap"] = shapv.reindex(data.cols).values
        if "mi" in rankers:
            out["mi"] = score_mi(Xs, ys, data, s).values
        return out

    def eval_fn(tr, va, idx):
        cols = [data.cols[i] for i in idx]
        p = fit_predict_cols(X.iloc[tr], y[tr], X.iloc[va], cols, data, seed)
        return average_precision_score(y[va], p)

    n_units = len(data.cols)
    ks = k_grid(n_units, cfg()["K_GRID_FRAC"])
    r = np.random.default_rng(seed)
    B = cfg()["B_SUBSAMPLES"]
    Zk = {k: np.zeros((B, n_units)) for k in ks}
    rank_sum = np.zeros(n_units)
    for b in range(B):
        rows = strat_subsample(y, cfg()["SUBSAMPLE_FRAC"], r, g)
        rk = consensus_rank(score_fn(rows, seed + b))
        rank_sum += rk
        order = np.argsort(rk, kind="stable")
        for k in ks:
            Zk[k][b, order[:k]] = 1
    phi = np.nan_to_num(np.array([nogueira_stability(Zk[k]) for k in ks]), nan=0.0)
    folds = cv_splits(y, g, cfg()["INNER_FOLDS"], seed)
    ap = np.zeros((len(folds), len(ks)))
    for f, (tr, va) in enumerate(folds):
        if cfg().get("CONSISTENT_INNER"):
            subsets = frequency_orders(tr, y, g, score_fn, ks, cfg()["B_INNER"], seed + 50 * f,
                                       np.random.default_rng(seed + f))
        else:
            order = np.argsort(consensus_rank(score_fn(tr, seed)), kind="stable")
            subsets = {k: order[:k] for k in ks}
        for j, k in enumerate(ks):
            ap[f, j] = eval_fn(tr, va, subsets[k])
    return dict(ks=ks, Zk=Zk, rank_sum=rank_sum, phi=phi, ap=ap, B=B)


def sa_choose(st, data, lam, one_se=True):
    ks, ap, phi = st["ks"], st["ap"], st["phi"]
    apm = ap.mean(0)
    J = (1 - lam) * apm / apm.max() + lam * phi
    jb = int(np.argmax(J))
    F = ap.shape[0]
    se = (1 - lam) * ap[:, jb].std(ddof=1) / math.sqrt(F) / apm.max() if F > 1 else 0.0
    j_star = min(j for j in range(len(ks)) if J[j] >= J[jb] - se) if one_se else jb
    k_star = ks[j_star]
    pi = st["Zk"][k_star].mean(0)
    order = np.lexsort((st["rank_sum"] / st["B"], -pi))
    return dict(cols=[data.cols[i] for i in order[:k_star]], k=k_star, k_grid=ks, J=J.tolist(),
                phi=phi.tolist(), ap=apm.tolist(), phi_star=float(phi[j_star]))


# --------------------------------------------------------------------------------------- one fold
def fold_setup(data, rep, fold, outer_groups):
    OG = data.groups if outer_groups is None else outer_groups
    outer = cv_splits(data.y, OG, cfg()["OUTER_FOLDS"], cfg()["SEED"] + 100 * rep)
    tr, te = outer[fold]
    seed = cfg()["SEED"] + 100 * rep + fold
    r = np.random.default_rng(seed)
    G = data.groups
    fs = strat_subsample(data.y[tr], cfg()["MAX_FS_ROWS"], r, None if G is None else G[tr]) \
        if len(tr) > cfg()["MAX_FS_ROWS"] else np.arange(len(tr))
    return tr, te, seed, fs


def evaluate_selection(data, tr, te, seed, sel, method, tag, rep, fold, t_sel, nested=False, weighted=False):
    X, y, G, W = data.X, data.y, data.groups, data.weights
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    gtr = None if G is None else G[tr]
    wtr = W[tr] if (weighted and W is not None) else None
    t, feasible = oof_threshold(Xtr, ytr, gtr, wtr, sel, data, seed)
    p = fit_predict_sel(Xtr, ytr, X.iloc[te], sel, data, seed, wtr)
    res = evaluate(y[te], p, t, None if W is None else W[te])
    if nested:
        t_n, feas_n = oof_threshold(Xtr, ytr, gtr, wtr, sel, data, seed, method=method, nested=True)
        res.update(threshold_nested=t_n, threshold_nested_feasible=feas_n)
        res.update(threshold_metrics(y[te], p, t_n, "n_"))
    res.update(dataset=data.name, method=method, check=tag, repeat=rep, fold=fold, n_train=len(tr),
               n_test=len(te), n_selected=len(sel["cols"]), k=sel.get("k", len(sel["cols"])),
               select_time_s=t_sel, threshold_feasible=feasible, n_dummies=sel.get("n_dummies", np.nan),
               selected="|".join(sel["cols"]), universe="|".join(data.cols))
    return res


def run_task(data, kind, tag, rep, fold, n_threads, main_sel=None):
    """kind: 'main_full' (all strategies), 'main_new' (new strategies + NONE/SA-AGFS check), 'sa_none',
    'sa_only', 'weighted', 'region'."""
    cfg()["N_JOBS"] = n_threads
    t_start = time.time()
    outer_groups = data.region if kind == "region" else None
    tr, te, seed, fs = fold_setup(data, rep, fold, outer_groups)
    X, y, G = data.X, data.y, data.groups
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    gtr = None if G is None else G[tr]
    Xfs, yfs = Xtr.iloc[fs].reset_index(drop=True), ytr[fs]
    gfs = None if gtr is None else gtr[fs]
    rows, sels, info = [], {}, []

    def add(method, sel, t_sel, nested=False, row_tag=None, weighted=False):
        rows.append(evaluate_selection(data, tr, te, seed, sel, method, row_tag or tag, rep, fold, t_sel,
                                       nested=nested, weighted=weighted))
        sels[(row_tag or tag, method)] = sel["cols"]

    if kind == "weighted":            # selection does not use weights: reuse the main selections
        for m in ("NONE", "SA-AGFS"):
            add(m, dict(cols=main_sel[m], k=len(main_sel[m])), 0.0, weighted=True)
        return dict(rows=rows, sels=sels, info=info, seconds=time.time() - t_start)

    # SA-AGFS through its cached state (identical to run_method("SA-AGFS"))
    t0 = time.time()
    st = sa_state(Xfs, yfs, gfs, data, seed)
    t_state = time.time() - t0
    sa = sa_choose(st, data, cfg()["LAMBDA"])
    nested = kind in ("main_full", "main_new")

    if kind == "main_rest":           # MICS / SSGI: the remaining strategies of the benchmark, same run
        add("SA-AGFS (lambda=0)", sa_choose(st, data, 0.0), t_state, row_tag="main")
        add("SA-AGFS (no 1-SE)", sa_choose(st, data, cfg()["LAMBDA"], one_se=False), t_state, row_tag="main")
        rest = [m for m in METHODS if m not in ("NONE", "SA-AGFS", "CPSS-Group", "Consensus-TopK")] + \
               ["SA-AGFS (single ranker)", "SA-AGFS (dummy-level)"]
        for m in rest:
            t0 = time.time()
            sel = run_method(m, Xfs, yfs, gfs, data, seed)
            add(m, sel, time.time() - t0, row_tag="main")
        return dict(rows=rows, sels=sels, info=info, seconds=time.time() - t_start)

    if kind in ("main_full", "main_new", "sa_none", "region"):
        t0 = time.time()
        add("NONE", run_method("NONE", Xfs, yfs, gfs, data, seed), time.time() - t0, nested=nested)
    add("SA-AGFS", sa, t_state, nested=nested)
    info.append(dict(dataset=data.name, check=tag, repeat=rep, fold=fold, k_grid=sa["k_grid"], J=sa["J"],
                     phi=sa["phi"], ap=sa["ap"], k=sa["k"]))
    if kind not in ("main_full", "main_new"):
        return dict(rows=rows, sels=sels, info=info, seconds=time.time() - t_start)

    # lambda grid (Supplementary Table S4) from the same state; lambda = 0.3 is the main analysis
    for lam in LAMBDAS:
        if lam == cfg()["LAMBDA"]:
            continue
        add("SA-AGFS", sa_choose(st, data, lam), t_state, row_tag=f"lambda_{lam}")
    if kind == "main_full":
        add("SA-AGFS (lambda=0)", sa_choose(st, data, 0.0), t_state)
        add("SA-AGFS (no 1-SE)", sa_choose(st, data, cfg()["LAMBDA"], one_se=False), t_state)
        others = [m for m in METHODS if m not in ("NONE", "SA-AGFS")] + \
                 ["SA-AGFS (single ranker)", "SA-AGFS (dummy-level)"]
    else:
        others = ["CPSS-Group", "Consensus-TopK"]
    for m in others:
        t0 = time.time()
        sel = run_method(m, Xfs, yfs, gfs, data, seed)
        add(m, sel, time.time() - t0)
    t0 = time.time()
    sel = select_dummy_matched(Xfs, yfs, gfs, data, seed, sa["k"])
    add("SA-AGFS (dummy-matched)", sel, time.time() - t0)
    return dict(rows=rows, sels=sels, info=info, seconds=time.time() - t_start)


# ------------------------------------------------------------------------------------- scheduling
def task_list(dataset):
    """(kind, tag, settings) per survey; each is run for every outer fold."""
    if dataset == "BDHS 2017-18":
        return [("main_full", "main", {}), ("sa_only", "a_consistent_inner", {"CONSISTENT_INNER": True}),
                ("sa_only", "b_cluster_subsamples", {"GROUP_AWARE_SUBSAMPLE": True}),
                ("sa_none", "d_no_measures", {}), ("weighted", "f_weighted", {}), ("region", "g_region_folds", {})]
    if dataset == "MICS 2022":
        return [("main_full", "main", {}), ("sa_only", "a_consistent_inner", {"CONSISTENT_INNER": True}),
                ("region", "g_region_folds", {}), ("sa_only", "grid_to_d_minus_1", {"K_EXTEND": True})]
    return [("main_full", "main", {}), ("sa_only", "a_consistent_inner", {"CONSISTENT_INNER": True}),
            ("sa_only", "b_cluster_subsamples", {"GROUP_AWARE_SUBSAMPLE": True}),
            ("sa_none", "d_no_measures", {}), ("sa_none", "e_no_designation_fields", {}),
            ("weighted", "f_weighted", {}), ("region", "g_region_folds", {})]


def task_path(dataset, tag, rep, fold, tasks_dir=None):
    return os.path.join(tasks_dir or TASKS, f"{dataset.replace(' ', '_')}__{tag}__r{rep + 1}_f{fold + 1}.pkl")


def worker(data, kind, tag, settings, rep, fold, n_threads, main_sel, tasks_dir, base_config):
    import pickle
    cfg().update(base_config)
    path = task_path(data.name, tag, rep, fold, tasks_dir)
    if os.path.exists(path):
        return path, 0.0, "skipped"
    d = data
    if tag == "d_no_measures":
        d = drop_columns(data, data.cfg["drop_measures"])
    if tag == "e_no_designation_fields":
        d = drop_columns(data, data.cfg["designation_fields"])
    try:
        with override(**settings):
            out = run_task(d, kind, tag, rep, fold, n_threads, main_sel)
    except Exception:
        return path, 0.0, "ERROR\n" + traceback.format_exc()
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, path)
    return path, out["seconds"], "done"


def verify_against_paper(data, folds):
    """Log whether NONE and SA-AGFS reproduce the submitted run (outputs_paper) for MICS and SSGI."""
    import pickle
    ref = os.path.join(HERE, "outputs_paper", "results_per_fold.csv")
    if not os.path.exists(ref):
        return
    paper = pd.read_csv(ref)
    for m in ("NONE", "SA-AGFS"):
        a = paper[(paper.dataset == data.name) & (paper.method == m)].set_index(["repeat", "fold"])
        if not len(a):
            continue
        diffs = []
        for r, f in folds:
            p = task_path(data.name, "main", r, f)
            if not os.path.exists(p):
                continue
            rows = pickle.load(open(p, "rb"))["rows"]
            b = [x for x in rows if x["method"] == m and x["check"] == "main"]
            if b and (r, f) in a.index:
                diffs.append(abs(b[0]["AP"] - a.loc[(r, f), "AP"]))
        if diffs:
            log(f"   VERIFY {data.name} {m}: max |AP - submitted AP| = {max(diffs):.6f} over {len(diffs)} folds")


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_survey(data, workers, n_threads, quick=False):
    import pickle
    from joblib import Parallel, delayed
    folds = [(r, f) for r in range(cfg()["OUTER_REPEATS"]) for f in range(cfg()["OUTER_FOLDS"])]
    if quick:
        folds = folds[:2]
    for kind, tag, settings in task_list(data.name):
        todo = [(r, f) for r, f in folds if not os.path.exists(task_path(data.name, tag, r, f))]
        if not todo:
            continue
        main_sels = {}
        if kind == "weighted":
            for r, f in todo:
                with open(task_path(data.name, "main", r, f), "rb") as fh:
                    s = pickle.load(fh)["sels"]
                main_sels[(r, f)] = {m: s[("main", m)] for m in ("NONE", "SA-AGFS")}
        log(f"{data.name} | {tag}: {len(todo)} folds | {workers} processes x {n_threads} threads")
        t0 = time.time()
        done = 0
        base = dict(cfg())
        jobs = (delayed(worker)(data, kind, tag, settings, r, f, n_threads, main_sels.get((r, f)), TASKS, base)
                for r, f in todo)
        for path, secs, status in Parallel(n_jobs=workers, backend="loky", return_as="generator_unordered")(jobs):
            done += 1
            if status.startswith("ERROR"):
                log(f"   ERROR in {os.path.basename(path)}\n{status}")
            else:
                log(f"   {os.path.basename(path)} {status} ({secs / 60:.1f} min) | {done}/{len(todo)} | "
                    f"{(time.time() - t0) / 60:.1f} min elapsed")
        if tag == "main":
            verify_against_paper(data, folds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="BDHS, MICS or SSGI")
    ap.add_argument("--quick", action="store_true", help="two folds per task (code check)")
    ap.add_argument("--test", action="store_true", help="code test: small samples, demo settings, no xgboost needed")
    args = ap.parse_args()
    global OUT, TASKS
    if args.test:
        from sa_agfs.config import use_demo_settings
        use_demo_settings()
        cfg().update(MAX_FS_ROWS=800, MAX_OOF_ROWS=1200)
        OUT = os.path.join(HERE, "rev_outputs_test2")
        TASKS = os.path.join(OUT, "tasks")
    os.makedirs(TASKS, exist_ok=True)
    if os.name == "nt":  # keep Windows awake while this script runs (reverts when it ends)
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    import joblib, sklearn  # noqa: E401
    info = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, joblib=joblib.__version__,
                xgboost=__import__("xgboost").__version__ if HAS_XGB else None, cpus=os.cpu_count(),
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"START {json.dumps(info)}")
    if not HAS_XGB and not args.test:
        log("xgboost is not installed: stop.")
        return 1
    plan = [("MICS", lambda: load_mics(os.path.join(HERE, "final_data_mics_thai22.csv")), 15, 1),
            ("SSGI", lambda: load_ssgi(os.path.join(HERE, "SSGI24.csv")), 4, 1),
            ("BDHS", lambda: load_bdhs(os.path.join(HERE, "Bangladesh 2017-18", "BDKR7RDT", "BDKR7RFL.DTA")), 15, 1)]
    for key, loader, workers, threads in plan:
        if args.only and args.only.upper() != key:
            continue
        data = loader()
        if args.test:
            idx = np.random.default_rng(0).choice(len(data.y), size=min(1500, len(data.y)), replace=False)
            data = SurveyData(data.name, data.X.iloc[idx], data.y[idx],
                              None if data.groups is None else data.groups[idx],
                              None if data.weights is None else data.weights[idx], data.cat_cols, data.outcome,
                              region=data.region[idx], flow=data.flow, cfg=data.cfg)
            workers, threads = 2, 1
        log(f"{data.name}: n={len(data.y)}, positives={int(data.y.sum())}, d={len(data.cols)}, "
            f"categorical={len(data.cat_cols)}, clusters={None if data.groups is None else len(set(data.groups))}")
        with open(os.path.join(OUT, f"flow_{key}.json"), "w") as fh:
            json.dump(dict(data.flow, cat_cols=data.cat_cols, num_cols=data.num_cols), fh, default=str)
        run_survey(data, workers, threads, args.quick or args.test)
    log("ALL DONE")
    with open(os.path.join(OUT, "DONE.txt"), "w") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
