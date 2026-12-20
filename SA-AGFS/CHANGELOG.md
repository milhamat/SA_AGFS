# Changelog

## 2.1.0 (December 2026): second revision, version used in the paper

- DHS task: Bangladesh DHS 2017-18 children's recode (`BDKR7RFL.DTA`, 30 candidate questions) replaces the
  file distributed as Indonesia DHS 2017, which proved to be a DHS model dataset.
- `datasets_config.py` holds the exact configuration of the revised analysis (candidate lists 30 / 19 / 24).
- `docs/candidate_variables.md`: candidate questions and codebook mapping; MICS omitted items listed.
- `results/`: supplementary tables and non-identifying fold-level results behind Tables 2 and 5-10.
- `table8_ablation.csv` also reports AP to four decimals.
- Table 4 / Figure 2 reference values no longer include the withdrawn DHS file.

## 2.0.0 (December 2026): revised manuscript

### New analyses

- Two stability-based comparators on the same question groups and folds:
  - CPSS-Group (complementary pairs stability selection);
  - Consensus-TopK (consensus ranking without stability term or frequency aggregation).
- Ablation with dummy-level units truncated at the same number of questions as SA-AGFS (matched group budget). Jaccard overlap with SA-AGFS per fold.
- Nested-OOF thresholds for NONE and SA-AGFS, next to the main OOF thresholds.

### Reporting

- F2, MCC and Brier score with fold-level SD in Table 9, and the number of folds meeting the specificity floor.
- Corrected resampled (Nadeau–Bengio) 90% intervals for the paired AP differences and a non-inferiority margin of 0.01 AP. The Friedman/Nemenyi analysis is kept descriptive.
- Sensitivity analyses:
  - (a) frequency-based size evaluation inside inner folds;
  - (b) cluster-aware subsamples;
  - (d) without retained maternal and birth measurements;
  - (e) SSGI without fields overlapping the KRS criteria;
  - (f) survey weights;
  - (g) region-grouped outer folds;
  - λ grid and MICS size grid extended to d − 1.
- Rule-based reference for the SSGI household task.
- Record flow per survey, characteristics of analysed vs all records, and fold assignments with hashed cluster ids.

### Code

- The notebook was split into the `sa_agfs` package with a command-line entry point (`run.py`).
- Tables are now rebuilt from saved per-fold results.
- Smoke tests added.

## 1.0.0: submitted manuscript

- SA-AGFS and eleven comparators (MI, CHI2, mRMR, RFE-XGB, L1-LR, RF-PI, XGB-Fixed, XGB-Adaptive, Boruta, SHAP-TopK) on DHS 2017, MICS 2022 and SSGI 2024.
- Repeated nested cross-validation (5 × 3), F2 threshold with a specificity floor, Friedman/Nemenyi analysis and corrected resampled t-tests.
- Ablation: λ = 0, single ranker, no one-SE rule, dummy-level units.
