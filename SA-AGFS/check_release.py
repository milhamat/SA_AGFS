"""Check the repository before tagging release v2.1.0 (run from the SA-AGFS folder: python check_release.py)."""
import pathlib
import subprocess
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
need = ["summary.csv", "table7.csv", "table8.csv", "table9.csv", "table10_all.csv", "results_main.csv",
        "results_sensitivity.csv", "k_agreement.csv", "ranks.json", "s1_bdhs.json", "s1_mics_ssgi.json",
        "bdhs_cohort.json", "ssgi_cohort.json", "flow_BDHS.json", "flow_MICS.json", "flow_SSGI.json",
        "folds_BDHS.csv", "folds_MICS.csv", "folds_SSGI.csv"]
for f in need:
    if not (res / f).exists():
        fail(f"results/{f} missing")
for f in ["revision_run.py", "aggregate.py", "figures.py", "export_folds.py", "check_config_equivalence.py"]:
    if not (here / "revision" / f).exists():
        fail(f"revision/{f} missing")

# exact configuration of the reported run (see revision/README.md)
expected = {
    "BDHS 2017-18": dict(group_col="v001", weight_col="v005", region_col="v024"),
    "MICS 2022": dict(group_col=None, weight_col=None, region_col="HH7A"),
    "SSGI 2024": dict(group_col="PSU", weight_col="w_ind_final", region_col="P101"),
}
for name, keys in expected.items():
    if name not in DATASETS:
        fail(f"{name} missing from datasets_config.py")
        continue
    for k, v in keys.items():
        if DATASETS[name].get(k) != v:
            fail(f"{name}: {k} = {DATASETS[name].get(k)!r}, run used {v!r}")
    if not DATASETS[name].get("categorical"):
        fail(f"{name}: categorical list is empty")
if set(DATASETS["BDHS 2017-18"].get("special_missing", {})) != {"M19", "V437", "V438"}:
    fail("BDHS special_missing must set M19, V437 and V438 (codes of the run)")
for p in here.parent.glob("LANGKAH*.md"):
    fail(f"{p.name}: internal step list, remove it from the repository (git rm)")

for p in list(here.rglob("*.md")) + list(here.parent.glob("*.md")):
    s = p.read_text(encoding="utf-8", errors="ignore")
    if "pending" in s.lower():
        fail(f"{p.name} still says 'pending'")
    if "IDKR71" in s:
        fail(f"{p.name} still names the Indonesia DHS file")

try:
    tracked = subprocess.run(["git", "ls-files"], cwd=here.parent, capture_output=True, text=True).stdout
    if "__pycache__" in tracked or ".pyc" in tracked:
        fail("__pycache__ / .pyc files are tracked: git rm -r --cached SA-AGFS/sa_agfs/__pycache__ SA-AGFS/tests/__pycache__")
except FileNotFoundError:
    print("note: git not found, tracked-file check skipped")

print("OK: ready to tag v2.1.0" if ok else "Fix the items above before tagging.")
sys.exit(0 if ok else 1)
