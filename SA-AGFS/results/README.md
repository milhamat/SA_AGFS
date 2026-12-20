# Results of the paper (release v2.1.0, non-identifying)

These files are the outputs of the final run of the revised analysis (Bangladesh DHS 2017-18,
Thailand MICS 2022, Indonesia SSGI 2024; `python run.py all`, Python 3.9.23, scikit-learn 1.6.1,
XGBoost 2.1.4). They contain no survey values: only counts, metrics, question codes, fold numbers and
hashed cluster identifiers. The survey key in the file names is the key of `datasets_config.py`.

| Manuscript | File(s) |
|---|---|
| Table 2 (record flow, class totals) | `table2_flow.csv`, `table2_datasets.csv` |
| Supplementary Table S1 (candidates, analysed vs not analysed) | `tableS1_candidate_variables.csv`, `tableS1_cohort_comparison.csv` |
| Supplementary Table S2 (comparators, size grids) | `tableS2_comparators.csv`, `size_grids.csv` |
| Table 5 | `table5_benchmark_AP_ROC.csv` |
| Table 6, Supplementary Table S3 | `table6_stability_parsimony.csv`, `tableS3_jaccard_time.csv` |
| Table 7 | `table7_statistical_tests.csv`, `table7_formatted.csv` |
| Table 8 | `table8_ablation.csv` (AP to three and four decimals), `summary_all.csv` (unrounded means) |
| Table 9 | `table9_operating_point.csv` |
| Table 10, Supplementary Table S4 | `table10_main_checks.csv`, `tableS4_lambda_grid.csv`, `k_agreement.csv`, `ssgi_rule_reference.csv` |
| Fold-level results (all tables) | `results_per_fold.csv`, `sensitivity_per_fold.csv`, `selected_variables_per_fold.json`, `ssgi_rule_reference_per_fold.csv` |
| Fold assignments | `fold_assignments_<survey>.csv` (row id, hashed cluster id, repeat, fold, seed) |
| Numbers quoted in the text | `paper_numbers.json` |
| Figures 2-5 | `fig*.png` |

Rebuild the tables without the microdata:

```bash
python run.py tables --out results
python run.py figures --out results
```
