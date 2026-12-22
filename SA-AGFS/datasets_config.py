"""Survey configuration of the reported experiments (release v2.1.0).

These are the exact settings of the run that produced the paper's tables (``revision/revision_run.py``,
``rev_outputs2``, 9-10 Dec 2026). ``python revision/check_config_equivalence.py`` loads every survey both
ways and stops if the data differ. Only ``path`` may need editing: place the files in ``data/``.

For every survey:
  * ``path``, ``reader``, ``read_kwargs``: location and format of the survey file (not distributed);
  * ``target_rule``: outcome and record exclusions (see ``sa_agfs/data.py``);
  * ``features``: the candidate questions, in the order used by the run (ties are broken by this order);
  * ``categorical``: questions one-hot encoded with an explicit missing level (the others are numeric,
    imputed with the training median); in the run, questions with at most 12 distinct codes plus the
    nominal BDHS items V113, V116, M15 and V161 (Supplementary Table S1);
  * ``special_missing``: codebook non-response codes set to missing, as a list of codes or ">=N";
  * ``group_col``: cluster used for grouped outer and inner folds and for cluster-level half-samples (check b);
  * ``weight_col``: survey weight, rescaled to mean one, used only by check (f);
  * ``region_col``: region used for region-grouped outer folds (check g).
Measurements that define the outcome must never be predictors: they are listed in ``leakage_exclude``
and the loader stops if one of them appears in ``features``.
"""

DATASETS = {
    "BDHS 2017-18": dict(
        path="data/BDKR7RFL.DTA",            # Bangladesh DHS 2017-18 children's recode (Stata)
        reader="stata",
        read_kwargs={},
        target_rule="dhs_hw70",              # stunted = HW70 < -200; HW70 missing or >= 9996 excluded
        group_col="v001",                    # survey cluster (672 clusters in the analysed cohort)
        weight_col="v005",                   # sample weight, rescaled to mean one (check f)
        weight_scale=1.0,
        weight_normalise=True,
        region_col="v024",                   # division (check g)
        # 30 candidate questions: the 31 of the preliminary DHS dictionary less M18 (size at birth),
        # which the Bangladesh 2017-18 round did not collect. Upper-case names as in the paper.
        features=["M19", "H11", "B4", "H22", "H3", "H31", "H2", "H4", "H5", "H6", "H7", "H8", "H9", "M15",
                  "H34", "M4", "M5", "V024", "V025", "V101", "V106", "V113", "V116", "V136", "V137", "V161",
                  "V190", "V191", "V437", "V438"],
        categorical=["H11", "B4", "H22", "H3", "H31", "H2", "H4", "H5", "H6", "H7", "H8", "H9", "M15", "H34",
                     "V024", "V025", "V101", "V106", "V113", "V116", "V137", "V161", "V190"],
        special_missing={"M19": ">=9996",     # 9996 not weighed at birth, 9998 don't know
                         "V437": ">=9994",    # mother's weight: 9994 not present, 9995 refused, 9996 other
                         "V438": ">=9994"},   # mother's height: same codes
        leakage_exclude=[f"HW{i}" for i in range(2, 74)],  # HW2-HW73: child anthropometry, z-scores, flags
        drop_measures=["V437", "V438", "M19"],              # maternal weight/height, birth weight (check d)
        designation_fields=[],
        compare_cols=["b8", "v025", "v190", "v024"],        # characteristics: analysed vs all records
    ),
    "MICS 2022": dict(
        path="data/final_data_mics_thai22.csv",   # Thailand MICS 2022 harmonised analysis file (CSV)
        reader="csv",
        read_kwargs={"encoding": "utf-8-sig"},
        target_rule="column_equals",         # stunted = column `stunting` == 1 (HAZ2 < -2); the file already
        target_col="stunting",               # excludes the 869 children with missing or flagged HAZ2
        target_value=1,
        group_col=None,                      # the analysis file has no cluster id -> record-level folds
        weight_col=None,                     # no survey weight in the analysis file; check (f) not run for MICS
        weight_scale=1.0,
        region_col="HH7A",                   # province (check g)
        # 19 candidates = 29 preliminary candidates - 13 feeding items (BD5, BD6, BD8C, BD8D, BD8F-BD8N;
        # BD8E was not a preliminary candidate) + 3 derived variables of the harmonised file.
        features=["UB2", "HL4", "UB9", "BD2", "BD3", "BD4", "BD9", "BD7A", "BD7D", "BD7E", "IM11",
                  "melevel", "windex5", "HH6", "HH7", "HH7A", "DDS", "MDD", "NutritionSupport"],
        categorical=["UB2", "HL4", "UB9", "BD2", "BD3", "BD4", "BD9", "BD7A", "BD7D", "BD7E", "IM11",
                     "melevel", "windex5", "HH6", "HH7", "DDS", "MDD", "NutritionSupport"],
        special_missing={},                  # unanswered feeding items keep their own code 4 (a level)
        leakage_exclude=["stunting", "HAZ2", "WAZ2", "WHZ2", "BAZ2", "HAZFLAG", "WAZFLAG", "WHZFLAG",
                         "BAZFLAG", "AN4", "AN8", "AN11", "AN12"],
        drop_measures=[],
        designation_fields=[],
        compare_cols=["UB2", "HH6", "windex5", "HH7"],
    ),
    "SSGI 2024": dict(
        path="data/SSGI24.csv",              # SSGI 2024 microdata export (semicolon-separated, decimal comma)
        reader="csv",
        read_kwargs={"sep": ";", "decimal": ",", "encoding": "utf-8-sig"},
        target_rule="ssgi_p1202a",           # positive = P1202A == 1; records with P1202A not 1 or 2 excluded
        group_col="PSU",                     # census block (33,277 PSU in the analysed cohort)
        weight_col="w_ind_final",            # individual weight, rescaled to mean one (check f)
        weight_scale=1.0,
        weight_normalise=True,
        region_col="P101",                   # province (check g)
        features=["P902", "P915DK3", "P915GK3", "P1503", "P915FK3", "P910", "P409_ayah", "P410_ayah",
                  "P410_IBU", "P409_IBU", "P903", "P901", "P915EK2", "P914", "P913", "P801", "P807", "P804",
                  "P202", "P203", "P501", "P509", "P602", "P605"],
        categorical=["P902", "P910", "P409_ayah", "P410_ayah", "P410_IBU", "P409_IBU", "P915EK2", "P914",
                     "P913", "P801", "P807", "P804", "P203", "P501", "P509", "P605"],
        special_missing={},                  # don't-know codes (8, 88) kept as levels or values (Table S1)
        leakage_exclude=["P1202A"],
        drop_measures=["P1503", "P915FK3", "P915GK3"],      # maternal weight, birth weight, birth length (check d)
        designation_fields=["P501", "P509", "P901", "P902", "P903"],  # overlap with the KRS criteria (check e)
        compare_cols=["P202", "P203", "P501"],
        household_col=None,                  # household counts of Section 4.1: results/ssgi_unit_rule.json
    ),
}

# Rule-based reference for the SSGI household task (check e), as reported in Section 5.7: a record is
# flagged when the mother's age at pregnancy is below 20 or above 35 years or the pregnancy order exceeds
# three. The water, sanitation and birth-interval criteria are not applied because their SSGI response
# codes do not map one to one onto the programme definitions (results/ssgi_unit_rule.json, "rule_age_order").
KRS_RULE = dict(
    water_col="P501", unimproved_water_codes=[],     # not applied
    toilet_col="P509", unimproved_toilet_codes=[],   # not applied
    age_col="P903", age_low=20, age_high=35,
    interval_col=None, interval_max_months=24,       # not applied
    order_col="P901", order_max=3,
)

# Labels of Figure 5 (Supplementary Table S1).
VARIABLE_LABELS = {}


# Consistency check (run: python datasets_config.py)
if __name__ == "__main__":
    for name, d in DATASETS.items():
        print(f"{name}: {len(d['features'])} candidate questions, {len(d['categorical'])} categorical, "
              f"groups={d['group_col']}, weights={d['weight_col']}, regions={d['region_col']}")
    assert [len(d["features"]) for d in DATASETS.values()] == [30, 19, 24]
    for d in DATASETS.values():
        assert set(d["categorical"]) <= set(d["features"])
