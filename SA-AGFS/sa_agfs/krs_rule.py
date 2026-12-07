"""Rule-based reference for the SSGI household task (check e).

Nationally, a target family is classified as at risk of stunting when it has one or more risk factors,
screened for sanitation, access to clean water, the maternal "4T" conditions (too young, too old, too
close, too many) and modern contraceptive use (BKKBN RAN-PASTI 2021; BPS SiRuSa metadata). The rule
flags a household meeting at least one criterion available among the SSGI candidates; contraceptive use
is not available. The numeric 4T thresholds are not given in those sources: set them in
``datasets_config.KRS_RULE`` from the programme guideline.
"""
import numpy as np
import pandas as pd

from .config import CONFIG
from .evaluation import threshold_metrics
from .resampling import cv_splits


def krs_rule(X, rule):
    """1 if the household meets at least one available KRS criterion, else 0."""
    flag = np.zeros(len(X), dtype=bool)

    def col(c):
        return X[c] if c in X.columns else None

    w, t = col(rule["water_col"]), col(rule["toilet_col"])
    if w is not None and rule["unimproved_water_codes"]:
        flag |= w.astype(str).isin([str(v) for v in rule["unimproved_water_codes"]]).values
    if t is not None and rule["unimproved_toilet_codes"]:
        flag |= t.astype(str).isin([str(v) for v in rule["unimproved_toilet_codes"]]).values
    a, iv, o = (pd.to_numeric(col(c), errors="coerce") if col(c) is not None else None
                for c in (rule["age_col"], rule["interval_col"], rule["order_col"]))
    if a is not None:
        flag |= ((a < rule["age_low"]) | (a > rule["age_high"])).fillna(False).values
    if iv is not None:
        flag |= (iv < rule["interval_max_months"]).fillna(False).values
    if o is not None:
        flag |= (o > rule["order_max"]).fillna(False).values
    return flag.astype(int)


def evaluate_krs_rule(survey, rule):
    """Recall, precision, specificity, alert rate and MCC of the rule on the outer test folds."""
    rows = []
    for rep in range(CONFIG["OUTER_REPEATS"]):
        for fold, (_, te) in enumerate(cv_splits(survey.y, survey.groups, CONFIG["OUTER_FOLDS"],
                                                 CONFIG["SEED"] + 100 * rep)):
            pred = krs_rule(survey.X.iloc[te], rule)
            m = threshold_metrics(survey.y[te], pred.astype(float), 0.5, "")
            rows.append(dict(repeat=rep, fold=fold,
                             **{k: m[k] for k in ["recall", "precision", "specificity", "alert_rate", "MCC"]}))
    return pd.DataFrame(rows)
