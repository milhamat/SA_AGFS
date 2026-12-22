# Data preparation

The survey microdata are not part of this repository. This page explains:

- where to obtain the files;
- how the outcomes and exclusions are defined;
- what `datasets_config.py` contains (the exact settings of the reported run).

## 1. Data access

| Survey | Data owner | Access | File expected in `data/` |
|---|---|---|---|
| Bangladesh DHS 2017-18 | The DHS Program (ICF) | free registration and project approval at https://dhsprogram.com | `BDKR7RFL.DTA` (children's recode, Stata) |
| Thailand MICS 2022 | UNICEF / National Statistical Office of Thailand | free registration at https://mics.unicef.org/surveys | `final_data_mics_thai22.csv` (harmonised analysis file, CSV) |
| Indonesia SSGI 2024 | Health Development Policy Agency (BKPK), Ministry of Health | on request | `SSGI24.csv` (microdata export, `;`-separated, decimal comma) |

File names and readers can be changed in `datasets_config.py` (`path`, `reader` = `stata`, `spss` or `csv`).

The MICS file is the harmonised analysis file of the preliminary pipeline: it holds the children under five with a valid, unflagged HAZ2 (9,769 of 10,638), the binary outcome column `stunting` (HAZ2 < −2) and the derived variables DDS, MDD and NutritionSupport. The SSGI file is read as delivered; no cleaning step is applied by this code beyond the exclusions below.

`python revision/check_config_equivalence.py` loads every survey with the code of the reported run (`revision/revision_run.py`) and with `datasets_config.py`, and stops if candidate values, categorical/numeric split, outcome, clusters, weights, regions or record counts differ.

## 2. Outcomes and exclusions

The surveys are analysed separately. Records are never pooled.

| Survey | Positive class | Records excluded | Unit |
|---|---|---|---|
| BDHS 2017-18 | `HW70 < -200` (height-for-age z-score × 100 below −2) | `HW70` missing, or special codes 9996-9999 | child |
| MICS 2022 | `stunting = 1` (HAZ2 < −2) | none in the analysis file (missing or flagged HAZ2 already excluded) | child |
| SSGI 2024 | `P1202A = 1` (family designated at risk of stunting, KRS) | `P1202A` not 1 or 2 | household record |

`python run.py data` writes `table2_flow.csv` with the stepwise counts and class totals of Table 2:

- raw records;
- records without an outcome;
- records with special codes or flags;
- analysed records, positives and negatives.

For SSGI it also counts the households with more than one record when `household_col` is set.

`compare_cols` lists characteristics that are compared between all raw records and the analysed records. The result is written to `tableS1_cohort_comparison.csv`.

## 3. Candidate questions

`datasets_config.py` lists, for every survey (Supplementary Table S1):

- `features`: the candidate questions (30 BDHS, 19 MICS, 24 SSGI; `candidate_variables.md`), in the order of the run;
- `categorical`: questions one-hot encoded with an explicit missing level. In the run these were the questions with at most 12 distinct codes plus the nominal BDHS items V113, V116, M15 and V161; the lists are written out in full;
- `special_missing`: codebook non-response codes set to missing before encoding. BDHS: `M19` ≥ 9996 (not weighed, don't know), `V437` and `V438` ≥ 9994 (not present, refused, other). MICS and SSGI: none; their don't-know codes (4; 8 or 88) stay as their own level or value.

### Leakage control

Measurements that define or derive from the outcome are never predictors. The code stops if one of them appears in `features` (`leakage_exclude`):

- DHS: `HW2`-`HW73` (child weight, height, z-scores and flags);
- MICS: anthropometry module, `HAZ2`, `WAZ2`, `WHZ2`, `BAZ2` and their flags;
- SSGI: `P1202A`.

Some measurements do not depend on the child's current anthropometry and remain allowed as predictors:

- maternal height and weight (DHS `V438`, `V437`; SSGI `P1503`);
- the child's size, weight and length at birth (DHS `M18`, `M19`; SSGI `P915FK3`, `P915GK3`).

Sensitivity check (d) removes them (`drop_measures`).

## 4. Design variables

| Key | BDHS 2017-18 | MICS 2022 | SSGI 2024 | Used for |
|---|---|---|---|---|
| `group_col` | `v001` (cluster, 672) | none in the analysis file | `PSU` (census block, 33,277) | grouped outer and inner folds; cluster-level half-samples and subsamples (check b) |
| `weight_col` | `v005`, rescaled to mean one | none | `w_ind_final`, rescaled to mean one | survey-weighted training and AP (check f) |
| `region_col` | `v024` (division) | `HH7A` (province) | `P101` (province) | region-grouped outer folds (check g) |

Without `group_col`, folds are stratified at record level. This was the case for MICS in the paper.

## 5. SSGI: overlap with the KRS designation

The KRS designation screens target families for:

- sanitation and access to clean water;
- the four maternal risk conditions (too young, too old, too closely spaced, too many births);
- modern contraceptive use.

Five SSGI candidates correspond to these criteria and are listed in `designation_fields`:

- `P501`: drinking-water source;
- `P509`: toilet facility;
- `P903`: mother's age at pregnancy;
- `P902`: birth interval;
- `P901`: pregnancy order.

Check (e) reruns the benchmark without these fields. `python run.py krs` evaluates the rule-based reference of Section 5.7, set in `KRS_RULE`: a record is flagged when the mother's age at pregnancy is below 20 or above 35 years or the pregnancy order exceeds three. The water, sanitation and birth-interval criteria are not applied, because their SSGI response codes do not map one to one onto the programme definitions (BKKBN RAN-PASTI 2021; BPS SiRuSa metadata).

## 6. Privacy

- Keep the survey files in `data/`, which `.gitignore` excludes. Never commit microdata.
- `results/folds_*.csv` stores the row number, the repeat, the outer fold and a hash of the cluster id. It contains no survey values.
- Share only aggregate outputs (tables, fold-level metrics, selected question codes) unless the data owners allow more.
