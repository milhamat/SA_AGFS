"""Survey configuration: edit this file before running on the real data.

Fill in, for every survey:
  * ``path``: location of the survey file (the files are not distributed with this repository);
  * ``features``: the candidate questions (30 BDHS, 19 MICS, 24 SSGI; Supplementary Table S1);
  * ``categorical``: the nominal/ordinal questions (one-hot encoded with an explicit missing level);
  * ``special_missing``: codebook non-response codes set to missing, e.g. {"m18": [8, 9]};
  * the identifiers used by the design-aware analyses (``group_col``, ``weight_col``, ``region_col``,
    ``household_col``).
Measurements that define the outcome (child height, weight, z-scores and their flags) must never be
predictors: they are listed in ``leakage_exclude`` and rejected if they appear in ``features``.
"""

DATASETS = {
    "BDHS 2017-18": dict(
        path="data/BDKR7RFL.DTA",            # Bangladesh DHS 2017-18 children's recode (Stata)
        reader="stata",
        target_rule="dhs_hw70",              # stunted = HW70 < -200
        group_col="v001",                    # survey cluster (672 clusters in the analysed cohort)
        weight_col="v005",
        weight_scale=1e-6,                   # v005 is stored x 1,000,000
        # 30 candidate questions: the 31 of the preliminary DHS dictionary less m18 (size at birth),
        # which the Bangladesh 2017-18 round did not collect (Supplementary Table S1).
        features=["b4", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h11", "h22", "h31", "h34",
                  "m4", "m5", "m15", "m19", "v024", "v025", "v101", "v106", "v113", "v116", "v136",
                  "v137", "v161", "v190", "v191", "v437", "v438"],
        categorical=None,                    # <-- list of categorical questions
        special_missing={},                  # e.g. {"m18": [8, 9]}
        leakage_exclude=[f"hw{i}" for i in range(2, 74)],  # HW2-HW73: child anthropometry, z-scores, flags
        region_col="v024",                   # province (check g)
        drop_measures=["v437", "v438", "m19"],              # maternal weight/height, birth weight (check d)
        designation_fields=[],
        compare_cols=["b8", "v025", "v190", "v024"],        # characteristics: analysed vs all records
    ),
    "MICS 2022": dict(
        path="data/ch.sav",                  # Thailand MICS 2022 harmonised analysis file, children under five (SPSS)
        reader="spss",
        target_rule="mics_haz2",             # stunted = HAZ2 < -2, flagged records excluded
        group_col=None,                      # the analysis file has no cluster id -> record-level folds (as reported)
        weight_col="chweight",               # used only by check (f), if present
        weight_scale=1.0,
        # 19 candidates = 29 preliminary candidates - 13 feeding items (BD5, BD6, BD8C, BD8D, BD8F-BD8N;
        # BD8E was not a preliminary candidate) + 3 derived variables of the harmonised file.
        features=["UB2", "HL4", "UB9", "BD2", "BD3", "BD4", "BD9", "BD7A", "BD7D", "BD7E", "IM11",
                  "melevel", "windex5", "HH6", "HH7", "HH7A", "DDS", "MDD", "NutritionSupport"],
        categorical=None,
        special_missing={},
        leakage_exclude=["HAZ2", "WAZ2", "WHZ2", "BAZ2", "HAZFLAG", "WAZFLAG", "WHZFLAG", "BAZFLAG",
                         "AN4", "AN8", "AN11", "AN12"],     # add any other anthropometry-module (AN*) column
        region_col="HH7A",                   # province (check g replaces record-level folds by province folds)
        drop_measures=[],
        designation_fields=[],
        compare_cols=["UB2", "HH6", "windex5", "HH7"],
    ),
    "SSGI 2024": dict(
        path="data/ssgi2024_clean.csv",      # cleaned SSGI extract (CSV)
        reader="csv",
        target_rule="ssgi_p1202a",           # positive = P1202A == 1 (family designated at risk of stunting)
        group_col=None,                      # <-- census-block (PSU) id: the reported results grouped 33,277 blocks
        weight_col=None,
        weight_scale=1.0,
        features=["P901", "P902", "P903", "P910", "P913", "P914", "P915DK3", "P915EK2", "P915FK3",
                  "P915GK3", "P801", "P804", "P807", "P409_IBU", "P410_IBU", "P1503", "P409_ayah",
                  "P410_ayah", "P202", "P203", "P501", "P509", "P602", "P605"],
        categorical=None,
        special_missing={},
        leakage_exclude=["P1202A"],
        region_col=None,                     # <-- province column
        drop_measures=["P1503", "P915FK3", "P915GK3"],      # maternal weight, birth weight, birth length (check d)
        designation_fields=["P501", "P509", "P901", "P902", "P903"],  # overlap with the KRS criteria (check e)
        compare_cols=["P202", "P203", "P501"],
        household_col=None,                  # <-- household id, to count households with more than one record
    ),
}

# Rule-based reference for the SSGI household task (check e). Fill in the codes from the SSGI 2024
# codebook and verify the thresholds against the KRS programme guideline before running.
KRS_RULE = dict(
    water_col="P501", unimproved_water_codes=[],     # <-- P501 codes that are NOT improved sources
    toilet_col="P509", unimproved_toilet_codes=[],   # <-- P509 codes that are NOT improved facilities
    age_col="P903", age_low=20, age_high=35,         # mother's age at pregnancy (years): verify
    interval_col="P902", interval_max_months=24,     # birth interval: verify unit and threshold
    order_col="P901", order_max=3,                   # pregnancy order: verify threshold
)

# Optional labels for Figure 5, e.g. {"M5": "months of breastfeeding"}.
VARIABLE_LABELS = {}


# Consistency check (run: python datasets_config.py)
if __name__ == "__main__":
    for name, d in DATASETS.items():
        print(f"{name}: {len(d['features'] or [])} candidate questions")
    assert [len(d["features"]) for d in DATASETS.values()] == [30, 19, 24]
