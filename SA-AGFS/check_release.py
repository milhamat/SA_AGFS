"""Check the repository before tagging release v2.1.0 (run from the SA-AGFS folder: python check_release.py)."""
import pathlib
import sys

from datasets_config import DATASETS

ok = True


def fail(msg):
    global ok
    ok = False
    print("FAIL:", msg)


here = pathlib.Path(__file__).resolve().parent
sizes = {k: len(v["features"] or []) for k, v in DATASETS.items()}
if list(sizes.values()) != [30, 19, 24]:
    fail(f"candidate counts {sizes}, expected 30 / 19 / 24")
if "BDKR7RFL" not in DATASETS[next(iter(DATASETS))]["path"]:
    fail("first survey is not the Bangladesh DHS 2017-18 file")

res = here / "results"
need = ["table2_flow.csv", "table5_benchmark_AP_ROC.csv", "table6_stability_parsimony.csv",
        "table7_statistical_tests.csv", "table8_ablation.csv", "table9_operating_point.csv",
        "table10_main_checks.csv", "results_per_fold.csv", "sensitivity_per_fold.csv",
        "selected_variables_per_fold.json", "summary_all.csv", "tableS1_candidate_variables.csv"]
for f in need:
    if not (res / f).exists():
        fail(f"results/{f} missing")
if not list(res.glob("fold_assignments_*.csv")):
    fail("no results/fold_assignments_*.csv")
t8 = res / "table8_ablation.csv"
if t8.exists() and "(4 dp)" not in t8.read_text(encoding="utf-8"):
    fail("table8_ablation.csv has no four-decimal AP: run  python run.py tables --out results")

for p in list(here.rglob("*.md")) + list(here.parent.glob("*.md")):
    s = p.read_text(encoding="utf-8")
    for bad in ("pending", "TODO (authors): add the files"):
        if bad in s:
            fail(f"{p.name} still contains '{bad}'")
    if "IDKR71" in s:
        fail(f"{p.name} still names the Indonesia DHS file")
for p in here.rglob("*.csv"):
    if p.stat().st_size > 50e6:
        print("WARNING: large file (check that it holds no microdata):", p)

print("OK: ready to tag v2.1.0" if ok else "Fix the items above before tagging.")
sys.exit(0 if ok else 1)
