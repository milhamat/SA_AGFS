# SA-AGFS: Stability-Aware Adaptive Group Feature Selection

Reference implementation of the paper

> N. Mamuriyah, E. Noersasongko, Purwanto, S. Winarno and M. Ilham AT, "Stability-Aware Adaptive Group Feature Selection for Child Stunting and Household Stunting-Risk Classification on Heterogeneous Health Surveys", *International Journal of Intelligent Engineering and Systems* (paper ID 20268053, under review).

The code reproduces every table and figure of the paper and its Supplementary Material:

- the benchmark of 14 feature-selection strategies
- the ablation of SA-AGFS
- the operating-point analysis
- the sensitivity analyses
- the rule-based reference for the household stunting-risk task

## Version used in the paper

The revised manuscript (second revision, December 2026) corresponds to **release v2.1.0** (Git tag `v2.1.0`). That release contains:

- `datasets_config.py`: the exact configuration of the reported run (files, outcome rules, candidate questions and their order, categorical lists, non-response codes, clusters, weights and regions);
- `revision/`: the code of the reported run; `python revision/check_config_equivalence.py` verifies on the survey files that `datasets_config.py` reproduces its data;
- `docs/candidate_variables.md`: the candidate questions and their codebook mapping (Supplementary Table S1);
- `results/`: the supplementary tables and the non-identifying fold-level results behind Tables 2 and 5-10 (see `results/README.md` for the file-to-table map).

## What SA-AGFS does

Health surveys record many answers as categorical codes, so one-hot encoding splits a question into several dummy columns. SA-AGFS selects **whole survey questions** instead of dummies. For each outer training fold it:

1. ranks the questions by the average rank of three importance measures: XGBoost gain, mean |TreeSHAP| and mutual information, each summed over the dummies of a question;
2. measures how stable the top-*k* subsets are over 20 stratified half-samples (Nogueira stability index);
3. chooses the subset size *k* by maximising J(k) = (1 − λ) · AP(k) / max AP + λ · stability(k) with λ = 0.3. It then applies a one-standard-error rule that prefers the smallest adequate subset;
4. keeps the *k* questions selected most often across the half-samples.

The classifier is XGBoost. Its decision threshold maximises F2 under a specificity floor of 0.60 on out-of-fold predictions. Details are in [docs/method.md](docs/method.md).

The method is evaluated on three national surveys, each analysed separately:

| Survey | Task | Unit | Candidate questions |
|---|---|---|---|
| Bangladesh DHS 2017-18 | child stunting (HAZ < −2) | child | 30 |
| Thailand MICS 2022 | child stunting (HAZ < −2) | child | 19 |
| Indonesia SSGI 2024 | household designated at risk of stunting (P1202A) | household record | 24 |

An earlier draft used a file distributed as Indonesia DHS 2017. It proved to be a DHS model (training) dataset and was withdrawn; the revised paper analyses the Bangladesh DHS 2017-18 children's recode (`BDKR7RFL.DTA`) instead.

The evaluation uses repeated nested cross-validation (5 outer folds × 3 repeats, 3 inner folds). Outer folds are grouped by survey cluster for BDHS and by census block for SSGI.

## Repository structure

```
.
├── run.py                  command-line entry point (all steps of the pipeline)
├── datasets_config.py      exact configuration of the reported run (files, questions, codes, design columns)
├── sa_agfs/                Python package
│   ├── config.py           experiment settings and the list of strategies
│   ├── data.py             loading, outcome construction, record flow, synthetic demo data
│   ├── models.py           leakage-controlled preprocessing and the XGBoost classifier
│   ├── resampling.py       (grouped) CV splits, stratified subsamples, size grid
│   ├── stability.py        Nogueira stability and Jaccard similarity
│   ├── rankers.py          question-level rankers (MI, CHI2, mRMR, RFE, RF-PI, gain, SHAP, consensus)
│   ├── core.py             SA-AGFS and its dummy-level variant
│   ├── selectors.py        comparators (L1-LR, XGB-Fixed, Boruta, CPSS-Group, ...) and run_method
│   ├── evaluation.py       thresholds, metrics, repeated nested cross-validation
│   ├── statistics.py       corrected resampled t-test and intervals, Holm, Friedman/Nemenyi
│   ├── sensitivity.py      sensitivity checks (a)-(g) and the lambda/grid analysis
│   ├── krs_rule.py         rule-based reference for the SSGI household task
│   ├── reporting.py        Tables 5-10 and S3-S4 from the saved per-fold results
│   └── plots.py            Figures 2-5
├── notebooks/
│   └── SA_AGFS_revision_v2.ipynb   the same pipeline as a single notebook
├── tests/test_smoke.py     quick checks on synthetic data (pytest)
├── docs/
│   ├── method.md           algorithm, equations and comparators
│   ├── data_preparation.md data access, outcome definitions, configuration
│   └── reproducibility.md  settings, seeds, software, output files -> manuscript
├── data/README.md          where to place the survey files (not distributed)
├── results/README.md       non-identifying outputs of the paper (fold assignments, fold-level results, tables)
├── requirements.txt
└── CHANGELOG.md
```

## Installation

```bash
git clone https://github.com/<user>/<repository>.git
cd <repository>
python -m venv .venv && source .venv/bin/activate      # Python 3.9 was used for the paper
pip install -r requirements.txt
```

## Quick start (synthetic data)

```bash
python run.py all --demo
```

This command runs the whole pipeline on three small synthetic surveys and writes all tables and figures to `outputs_demo/`. It takes about 15 minutes (measured on a 4-core cloud machine without XGBoost). The numbers have no meaning; the run only checks that the code works. For a faster check, run `pytest -q`.

## Reproducing the paper

1. Obtain the survey files from the data owners and place them in `data/` under the names in `datasets_config.py` (see [docs/data_preparation.md](docs/data_preparation.md)).
2. `datasets_config.py` already holds the settings of the reported run; nothing needs to be filled in. It sets, per survey, the outcome rule, the candidate questions in the order of the run, the categorical questions, the non-response codes (BDHS `M19` ≥ 9996, `V437`/`V438` ≥ 9994), the clusters (BDHS `v001`, SSGI `PSU`), the weights (BDHS `v005`, SSGI `w_ind_final`, both rescaled to mean one), the regions (BDHS `v024`, MICS `HH7A`, SSGI `P101`) and the rule-based reference. Check it on your files:

```bash
python revision/check_config_equivalence.py   # must print "identical" for the three surveys
```

3. Install the versions of `requirements.txt` (Python 3.9, scikit-learn 1.6.1, XGBoost 2.1.4); other scikit-learn versions give different fold splits. Without `xgboost` the code falls back to scikit-learn models for testing only.
4. The numbers in the paper were produced by the code in [`revision/`](revision/README.md) (`revision_run.py`, then `aggregate.py` and `figures.py`); its outputs are in `results/`. The package pipeline below is the cleaned implementation of the same method and reads the same data through `datasets_config.py`:

```bash
python run.py all                   # everything, in the order below
python run.py data                  # Table 2 (record flow), Supplementary Table S1
python run.py benchmark             # 14 strategies + ablations -> results_per_fold.csv
python run.py sensitivity           # Table 10, Supplementary Table S4
python run.py krs                   # rule-based reference for the SSGI task
python run.py tables                # Tables 5-10, S3, S4 from the saved results
python run.py figures               # Figures 2-5
```

Useful options:

- `--methods NONE,SA-AGFS` runs a subset of strategies.
- `--no-ablation` skips the SA-AGFS variants.
- `--checks a,e,g` runs a subset of sensitivity checks.
- `--out <folder>` changes the output folder.

## Outputs

| Manuscript | File in `outputs/` |
|---|---|
| Table 2, Supplementary Table S1 | `table2_flow.csv`, `table2_datasets.csv`, `tableS1_candidate_variables.csv`, `tableS1_cohort_comparison.csv` |
| Table 4, Figure 2 | `table4_reference_pipeline.csv`, `fig2_reference_pipeline.png` |
| Tables 5 and 6, Supplementary Table S3 | `table5_benchmark_AP_ROC.csv`, `table6_stability_parsimony.csv`, `tableS3_jaccard_time.csv` |
| Table 7, Figure 4 | `table7_statistical_tests.csv`, `table7_formatted.csv`, `fig4_cd_diagrams.png` |
| Table 8 | `table8_ablation.csv` |
| Table 9 | `table9_operating_point.csv` |
| Table 10, Supplementary Table S4 | `table10_main_checks.csv`, `tableS4_lambda_grid.csv`, `k_agreement.csv`, `ssgi_rule_reference.csv` |
| Figure 3, Figure 5 | `fig3_pareto_ap_stability.png`, `fig5_selection_frequency.png` |
| Supplementary Table S2 (size grids) | `size_grids.csv` |
| Numbers quoted in the text | `paper_numbers.json` |
| Fold-level results | `results_per_fold.csv`, `selected_variables_per_fold.json`, `sensitivity_per_fold.csv`, `fold_assignments_*.csv` |

See [docs/reproducibility.md](docs/reproducibility.md) for column definitions, seeds and software versions. The outputs of the paper run, including the fold-level results and the fold assignments with hashed cluster identifiers, are in `results/` (file list in [results/README.md](results/README.md)). They contain no survey values.

## Using SA-AGFS on other data

```python
from sa_agfs.data import SurveyData
from sa_agfs.core import select_sa_agfs

# X: pandas DataFrame of candidate questions, y: 0/1 outcome, clusters: survey cluster ids (or None)
data = SurveyData("my survey", X, y, groups=clusters, cat_cols=["q1", "q4", "q7"])
sel = select_sa_agfs(data.X, data.y, data.groups, data, seed=2026)
print(sel["k"], sel["cols"])        # chosen size and selected questions
```

## Data availability

The survey microdata cannot be redistributed by the authors:

- Bangladesh DHS 2017-18: available on registration from The DHS Program;
- MICS: available on registration from UNICEF;
- SSGI: available on request from the Health Development Policy Agency of the Indonesian Ministry of Health.

The fold assignments in `results/` store hashed cluster identifiers only. Do not commit survey files; `data/` is excluded in `.gitignore`.

## Citation

If you use this code, please cite the paper above. The full citation will be added after publication.

## License

TODO: choose a license (for example MIT) and add a `LICENSE` file before making the repository public.

## Contact

Nimatul Mamuriyah, Doctoral Program in Informatics Engineering, Universitas Dian Nuswantoro, Semarang, Indonesia. nimatul@uib.ac.id
