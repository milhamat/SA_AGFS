"""Command-line entry point: reproduces every table and figure of the paper.

Examples
--------
python run.py all --demo                  # whole pipeline on synthetic data (code check, a few minutes)
python run.py all                         # whole pipeline on the surveys configured in datasets_config.py
python run.py benchmark                   # main benchmark + ablations only
python run.py sensitivity --checks a,e,g  # selected sensitivity checks
python run.py tables                      # rebuild the tables from the saved per-fold results
python run.py figures                     # rebuild the figures
"""
import argparse
import json
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from sa_agfs import plots  # noqa: E402
from sa_agfs.config import (ABLATIONS, CONFIG, DEMO_LAMBDAS, LAMBDAS, METHODS,  # noqa: E402
                            SENSITIVITY_CHECKS, use_demo_settings)
from sa_agfs.data import demo_surveys, describe_surveys, load_survey  # noqa: E402
from sa_agfs.evaluation import run_dataset  # noqa: E402
from sa_agfs.krs_rule import evaluate_krs_rule  # noqa: E402
from sa_agfs.models import HAS_XGB, xgb  # noqa: E402
from sa_agfs.reporting import make_tables  # noqa: E402
from sa_agfs.resampling import k_grid  # noqa: E402
from sa_agfs.sensitivity import run_sensitivity  # noqa: E402


def load_surveys(args):
    if args.demo:
        return demo_surveys()
    import datasets_config
    return [load_survey(name, cfg) for name, cfg in datasets_config.DATASETS.items()]


def step_data(args, surveys):
    flow = describe_surveys(surveys, args.out)
    print(flow.to_string(index=False))


def step_benchmark(args, surveys):
    methods = args.methods.split(",") if args.methods else METHODS + ([] if args.no_ablation else ABLATIONS)
    results, selections, curves = [], {}, []
    t0 = time.time()
    for data in surveys:
        print(f"Running {data.name}: n={len(data.y)}, candidate questions={len(data.cols)}", flush=True)
        df, sels, info, folds = run_dataset(data, methods, tag="main", export_folds=True)
        folds.to_csv(f"{args.out}/fold_assignments_{data.name.replace(' ', '_')}.csv", index=False)
        results.append(df)
        selections[data.name] = sels
        curves += info
    pd.concat(results, ignore_index=True).to_csv(f"{args.out}/results_per_fold.csv", index=False)
    with open(f"{args.out}/selected_variables_per_fold.json", "w") as fh:
        json.dump(selections, fh, indent=1)
    with open(f"{args.out}/sa_agfs_curves.json", "w") as fh:
        json.dump(curves, fh)
    pd.DataFrame([dict(dataset=s.name, d=len(s.cols), grid=str(k_grid(len(s.cols), CONFIG["K_GRID_FRAC"])))
                  for s in surveys]).to_csv(f"{args.out}/size_grids.csv", index=False)
    print(f"Benchmark runtime: {(time.time() - t0) / 60:.1f} min")


def step_sensitivity(args, surveys):
    checks = tuple(args.checks.split(",")) if args.checks else SENSITIVITY_CHECKS
    lambdas = DEMO_LAMBDAS if args.demo else LAMBDAS
    sens = run_sensitivity(surveys, checks=checks, lambdas=lambdas)
    sens.to_csv(f"{args.out}/sensitivity_per_fold.csv", index=False)


def step_krs(args, surveys):
    ssgi = [s for s in surveys if s.name.startswith("SSGI")]
    if args.demo or not ssgi:
        print("KRS rule reference skipped (needs the real SSGI file).")
        return
    import datasets_config
    folds = evaluate_krs_rule(ssgi[0], datasets_config.KRS_RULE)
    folds.to_csv(f"{args.out}/ssgi_rule_reference_per_fold.csv", index=False)
    folds.describe().round(3).to_csv(f"{args.out}/ssgi_rule_reference.csv")


def step_tables(args):
    return make_tables(args.out)


def step_figures(args, tabs=None):
    tabs = tabs or make_tables(args.out)
    labels = {}
    if not args.demo:
        import datasets_config
        labels = getattr(datasets_config, "VARIABLE_LABELS", {})
    plots.fig2_reference_pipeline(args.out)
    plots.fig3_pareto(tabs["agg"], tabs["methods"], tabs["datasets"], args.out)
    if tabs["t7"] is not None:
        plots.fig4_cd_diagrams(tabs["ranks"], tabs["t7"], tabs["datasets"], args.out)
    if all("SA-AGFS" in tabs["selections"][d] for d in tabs["datasets"]):
        plots.fig5_selection_frequency(tabs["selections"], tabs["universe"], tabs["datasets"], args.out, labels)
        plots.fig6_sa_agfs_curves(args.out, tabs["datasets"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["data", "benchmark", "sensitivity", "krs", "tables", "figures", "all"])
    p.add_argument("--demo", action="store_true", help="synthetic surveys and small settings (code check)")
    p.add_argument("--out", default=None, help="output folder (default: outputs, or outputs_demo with --demo)")
    p.add_argument("--methods", default=None, help="comma-separated subset of strategies for the benchmark")
    p.add_argument("--no-ablation", action="store_true", help="skip the SA-AGFS ablation variants")
    p.add_argument("--checks", default=None, help="comma-separated sensitivity checks (a,b,d,e,f,g,lam)")
    args = p.parse_args(argv)

    if args.demo:
        use_demo_settings()
    args.out = args.out or ("outputs_demo" if args.demo else CONFIG["OUT_DIR"])
    CONFIG["OUT_DIR"] = args.out
    os.makedirs(args.out, exist_ok=True)
    print(f"scikit-learn {sklearn.__version__} | xgboost {xgb.__version__ if HAS_XGB else 'not installed'} | "
          f"output folder: {args.out}{' | DEMO' if args.demo else ''}", flush=True)

    if args.step in ("tables",):
        step_tables(args)
        return 0
    if args.step == "figures":
        step_figures(args)
        return 0
    surveys = load_surveys(args)
    if args.step in ("data", "all"):
        step_data(args, surveys)
    if args.step in ("benchmark", "all"):
        step_benchmark(args, surveys)
    if args.step in ("sensitivity", "all"):
        step_sensitivity(args, surveys)
    if args.step in ("krs", "all"):
        step_krs(args, surveys)
    if args.step == "all":
        step_figures(args, step_tables(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
