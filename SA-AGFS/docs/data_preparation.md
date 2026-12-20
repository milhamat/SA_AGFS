# Data preparation

The survey microdata are not part of this repository. This page explains:

- where to obtain the files;
- how the outcomes and exclusions are defined;
- what to fill in `datasets_config.py`.

## 1. Data access

| Survey | Data owner | Access | File expected in `data/` |
|---|---|---|---|
| Bangladesh DHS 2017-18 | The DHS Program (ICF) | free registration and project approval at https://dhsprogram.com | `BDKR7RFL.DTA` (children's recode, Stata) |
| Thailand MICS 2022 | UNICEF / National Statistical Office of Thailand | free registration at https://mics.unicef.org/surveys | `ch.sav` (children under five, SPSS) |
| Indonesia SSGI 2024 | Health Development Policy Agency (BKPK), Ministry of Health | on request | `ssgi2024_clean.csv` |

File names and readers can be changed in `datasets_config.py` (`path`, `reader` = `stata`, `spss` or `csv`).

TODO (authors): describe here any cleaning step that produced the analysed MICS and SSGI files from the distributed files, or add that script to the repository.

## 2. Outcomes and exclusions

The surveys are analysed separately. Records are never pooled.

| Survey | Positive class | Records excluded | Unit |
|---|---|---|---|
| BDHS 2017-18 | `HW70 < -200` (height-for-age z-score × 100 below −2) | `HW70` missing, or special codes 9996-9999 | child |
| MICS 2022 | `HAZ2 < -2` | `HAZ2` missing, or `HAZFLAG = 1` | child |
| SSGI 2024 | `P1202A = 1` (family designated at risk of stunting, KRS) | `P1202A` not 1 or 2 | household record |

`python run.py data` writes `table2_flow.csv` with the stepwise counts and class totals of Table 2:

- raw records;
- records without an outcome;
- records with special codes or flags;
- analysed records, positives and negatives.

For SSGI it also counts the households with more than one record when `household_col` is set.

`compare_cols` lists characteristics that are compared between all raw records and the analysed records. The result is written to `tableS1_cohort_comparison.csv`.

## 3. Candidate questions

Fill in, for every survey, the lists of Supplementary Table S1:

- `features`: the candidate questions (30 BDHS, 19 MICS, 24 SSGI; listed in `candidate_variables.md`);
- `categorical`: questions treated as categorical. If left empty, questions with at most 12 distinct codes are treated as categorical; check this against the codebook;
- `special_missing`: codebook non-response codes set to missing before encoding, e.g. `{"m18": [8, 9], "h9": [8]}`.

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
| `group_col` | `v001` (cluster) | none in the analysis file | census-block (PSU) id | grouped outer and inner folds; cluster-aware subsamples (check b) |
| `weight_col` | `v005` (× 10⁻⁶) | `chweight` | none | survey-weighted training and AP (check f) |
| `region_col` | `v024` (province) | `HH7A` (province) | province column | region-grouped outer folds (check g) |
| `household_col` | – | – | household id | households with more than one record |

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

Check (e) reruns the benchmark without these fields. `python run.py krs` evaluates a rule that flags a household meeting at least one available criterion. Fill in `KRS_RULE` in `datasets_config.py`:

- the codes of unimproved water sources and toilet facilities;
- the thresholds for age, birth interval and pregnancy order, taken from the programme guideline.

The official sources consulted for the paper (BKKBN RAN-PASTI 2021; BPS SiRuSa metadata) do not give numeric thresholds.

## 6. Privacy

- Keep the survey files in `data/`, which `.gitignore` excludes. Never commit microdata.
- `fold_assignments_*.csv` stores the row number, the outer fold and a 10-character SHA-1 hash of the cluster id. It contains no survey values.
- Share only aggregate outputs (tables, fold-level metrics, selected question codes) unless the data owners allow more.
