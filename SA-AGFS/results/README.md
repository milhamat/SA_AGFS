# Results of the paper (release v2.1.0, non-identifying)

Outputs of the final run of the revised analysis (`rev_outputs2`, 255 tasks, 9-10 Dec 2026; Bangladesh
DHS 2017-18, Thailand MICS 2022, Indonesia SSGI 2024; Python 3.9.23, scikit-learn 1.6.1, XGBoost 2.1.4).
They contain no survey values: only counts, metrics, question codes, fold numbers and hashed cluster
identifiers. The code that produced them is in `../revision/`.

| Manuscript | File(s) |
|---|---|
| Table 2 (record flow, class totals) | `flow_BDHS.json`, `flow_MICS.json`, `flow_SSGI.json` |
| Supplementary Table S1 (candidates, codebook mapping, analysed vs not analysed) | `s1_bdhs.json`, `s1_mics_ssgi.json`, `bdhs_cohort.json`, `ssgi_cohort.json` |
| Tables 5 and 6, Supplementary Table S3 | `summary.csv` (unrounded means; `jacc`, `time` for S3) |
| Table 7 | `table7.csv` |
| Table 8 | `table8.csv` (unrounded) |
| Table 9 | `table9.csv` |
| Table 10, Supplementary Table S4 | `table10_all.csv`, `k_agreement.csv`, `ssgi_unit_rule.json` |
| Fig. 4 (average ranks) | `ranks.json` |
| Fold-level results (all tables) | `results_main.csv`, `results_sensitivity.csv` |
| Fold assignments | `folds_BDHS.csv`, `folds_MICS.csv`, `folds_SSGI.csv` (row id, hashed cluster id, repeat, fold) |
| Check against the submitted MICS/SSGI values | `verification_paper_run.csv` |
| Runtime | `runtime.json` |
| Figures 1-5 | `figures/fig1_framework.png` ... `figures/fig5_frequency.png` |

Rebuild the tables and figures from the task outputs of `revision/revision_run.py`:

```bash
python revision/aggregate.py <rev_outputs2/tasks> results
python revision/figures.py results results/figures
```
