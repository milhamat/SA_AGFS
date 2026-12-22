# Reproducibility

## 1. Settings

All settings are in `sa_agfs/config.py` (`CONFIG`). The values used for the paper:

| Setting | Value | Meaning |
|---|---|---|
| `SEED` | 2026 | base seed |
| `OUTER_FOLDS` × `OUTER_REPEATS` | 5 × 3 | 15 outer test folds |
| `INNER_FOLDS` | 3 | inner CV (subset size, OOF threshold) |
| `B_SUBSAMPLES`, `SUBSAMPLE_FRAC` | 20, 0.5 | half-samples for the stability estimate |
| `K_GRID_FRAC` | 0.1, …, 0.9 | size grid (fractions of d) |
| `LAMBDA` | 0.3 | weight of the stability term |
| `MIN_SPECIFICITY` | 0.60 | specificity floor of the threshold rule |
| `MAX_FS_ROWS`, `MAX_OOF_ROWS` | 30,000, 60,000 | shared selection / OOF subsamples (SSGI only) |
| `RFE_STEP`, `BORUTA_ITER` | 0.10, 20 | comparator settings |
| `CPSS_PAIRS`, `CPSS_TAU`, `CPSS_Q_FRAC` | 20, 0.75, 0.5 | CPSS-Group |
| `NI_MARGIN` | 0.01 | non-inferiority margin (AP) |

The sensitivity checks switch these flags temporarily:

- `CONSISTENT_INNER` (check a);
- `GROUP_AWARE_SUBSAMPLE` (check b);
- `USE_SURVEY_WEIGHTS` (check f);
- `K_EXTEND` (MICS grid extended to d − 1);
- `LAMBDA` (0, 0.1, 0.3, 0.5, 0.7).

`--demo` replaces the settings with `DEMO_SETTINGS`, which are small and meant for code checks only.

## 2. Seeds

| Stage | Seed |
|---|---|
| Outer split of repeat r | `SEED + 100·r` |
| Everything inside outer fold f of repeat r | `s = SEED + 100·r + f` |
| SSGI selection subsample and OOF subsample | generator seeded with `s` (identical for every strategy) |
| SA-AGFS half-samples | drawn from a generator seeded with `s`; ranking of half-sample b seeded with `s + b` |
| Frequency-based inner subsets (check a), inner fold f′ | half-samples from a generator seeded with `s + f′`; ranking of half-sample b seeded with `s + 50·f′ + 1000 + b` |
| Nested-OOF re-selection in OOF part f′ | selection seeded with `s + f′`; its subsample with `s + 7·f′` |

Every strategy therefore sees the same outer folds and the same subsamples.

## 3. Software

The paper used Python 3.9, scikit-learn 1.6.1 and XGBoost 2.1.4 (`requirements.txt`).

- For a fixed software stack the results are deterministic.
- Other versions of scikit-learn or XGBoost can change values in the third decimal.
- With scikit-learn ≥ 1.8, L1-LR uses the `saga` solver instead of `liblinear`, because the `penalty` argument of `LogisticRegressionCV` changed.
- Without XGBoost, the code falls back to scikit-learn models for testing only.

## 4. Runtime

The revised analysis ran on a laptop with an Intel Core i5-13450HX (10 cores, 16 threads) and 16 GB RAM, with the outer folds in parallel: about 5.1 h of wall-clock time for `python run.py all` (Python 3.9.23, scikit-learn 1.6.1, XGBoost 2.1.4).

## 5. Output files

| File | Content | Manuscript |
|---|---|---|
| `table2_flow.csv`, `table2_datasets.csv` | record flow, class totals, sample sizes | Table 2 |
| `tableS1_candidate_variables.csv`, `tableS1_cohort_comparison.csv` | candidate questions and types; characteristics of analysed vs all records | Supplementary Table S1 |
| `results_per_fold.csv` | one row per survey × strategy × outer fold (columns below) | Tables 5-9 |
| `selected_variables_per_fold.json` | selected questions per survey, strategy and fold | Figure 5, Table 8 |
| `sa_agfs_curves.json` | AP(k), Φ(k), J(k) and k\* of SA-AGFS per fold | Figure 6 (not in the paper) |
| `fold_assignments_<survey>.csv` | row id, hashed cluster id, repeat, fold, seed | repository |
| `size_grids.csv` | integer size grid per survey | Supplementary Table S2 |
| `summary_all.csv` | means, SDs, stability and Jaccard per strategy | Tables 5, 6, 8 |
| `table5_benchmark_AP_ROC.csv` | AP and ROC-AUC, mean ± SD | Table 5 |
| `table6_stability_parsimony.csv` = `tableS3_jaccard_time.csv` | questions kept, Nogueira stability, Jaccard, time | Table 6, Supplementary Table S3 |
| `table7_statistical_tests.csv`, `table7_formatted.csv` | paired differences, corrected 90% CI, Holm p, non-inferiority, ranks, Friedman, CD | Table 7 |
| `table8_ablation.csv` | ablation incl. dummy-level matched budget; AP also to four decimals | Table 8 |
| `table9_operating_point.csv` | operating point, mean (SD); folds meeting the floor; main and nested OOF | Table 9 |
| `sensitivity_per_fold.csv` | per-fold results of every check | Table 10, Supplementary Table S4 |
| `table10_main_checks.csv`, `tableS4_lambda_grid.csv`, `table10_sensitivity.csv` | AP of SA-AGFS and NONE, stability and k per check | Table 10, Supplementary Table S4 |
| `k_agreement.csv` | agreement of k\* between the main and the frequency-based inner rule | Section 5.7 |
| `ssgi_rule_reference.csv`, `ssgi_rule_reference_per_fold.csv` | recall, precision, specificity, alert rate, MCC of the KRS rule | Section 5.7 |
| `table4_reference_pipeline.csv`, `fig2_reference_pipeline.png` | preliminary single-split pipeline | Table 4, Figure 2 |
| `fig3_pareto_ap_stability.png`, `fig4_cd_diagrams.png`, `fig5_selection_frequency.png` | figures | Figures 3-5 |
| `paper_numbers.json` | values quoted in the text | text |

### Main columns of `results_per_fold.csv`

| Column | Meaning |
|---|---|
| `dataset`, `method`, `check`, `repeat`, `fold` | identifiers (`check` = `main` for the benchmark) |
| `AP`, `ROC_AUC`, `Brier`, `prevalence` | held-out metrics of the outer test fold |
| `AP_w`, `Brier_w` | survey-weighted metrics (when weights are available) |
| `threshold`, `threshold_feasible` | OOF threshold and whether the specificity floor was met on OOF predictions |
| `t_recall`, `t_precision`, `t_specificity`, `t_alert_rate`, `t_F1`, `t_F2`, `t_MCC`, `t_bal_acc`, `t_TP` … `t_TN` | held-out metrics at the OOF threshold |
| `d_*` | the same at threshold 0.5 |
| `threshold_nested`, `n_*` | nested-OOF threshold and held-out metrics (NONE, SA-AGFS) |
| `n_train`, `n_test` | outer training and test sizes (used by the corrected t-test) |
| `n_selected`, `k`, `n_dummies` | questions kept, chosen size, dummies kept (dummy-level variants) |
| `select_time_s` | selection time in seconds |
| `selected`, `universe` | selected and candidate questions, separated by `\|` |

## 6. Checklist

1. `pytest -q` passes.
2. `python revision/check_config_equivalence.py` prints "identical" for the three surveys (`datasets_config.py` = settings of the reported run).
3. `python run.py data` reproduces the counts of Table 2.
4. `python run.py all` with XGBoost 2.1.4 installed.
5. Compare `table5_benchmark_AP_ROC.csv` and `table6_stability_parsimony.csv` with Tables 5 and 6 of the paper.
