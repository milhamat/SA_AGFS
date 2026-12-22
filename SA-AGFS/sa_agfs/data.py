"""Survey loading, target construction, record flow and synthetic demo data.

Each survey is loaded and analysed separately; records are never pooled across surveys.

| Survey            | Positive class                | Excluded records                     |
|-------------------|-------------------------------|--------------------------------------|
| BDHS 2017-18 (KR) | HW70 < -200 (HAZ x 100)       | HW70 missing or >= 9996              |
| MICS 2022         | column ``stunting`` == 1      | none (already excluded in the file)  |
| SSGI 2024         | P1202A == 1 (KRS designation) | P1202A not in {1, 2}                 |

``datasets_config.py`` holds the exact settings of the reported run; ``revision/check_config_equivalence.py``
verifies on the real files that this loader gives the same data as ``revision/revision_run.py``.
"""
import os

import numpy as np
import pandas as pd


class SurveyData:
    """One survey: raw predictors X, binary target y, optional clusters, weights and regions."""

    def __init__(self, name, X, y, groups=None, weights=None, cat_cols=None, outcome="", region=None,
                 flow=None, compare=None, cfg=None):
        self.name, self.outcome = name, outcome
        self.region = None if region is None else np.asarray(region)
        self.flow, self.compare, self.cfg = (flow or {}), compare, (cfg or {})
        self.y = np.asarray(y, dtype=int)
        self.groups = None if groups is None else np.asarray(groups)
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        cat_cols = [] if cat_cols is None else [c for c in cat_cols if c in X.columns]
        self.cat_cols = cat_cols
        self.num_cols = [c for c in X.columns if c not in cat_cols]
        X = X.copy()
        for c in cat_cols:  # categorical codes are labels, not quantities
            X[c] = X[c].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        self.X = X.reset_index(drop=True)
        self.cols = list(X.columns)

    def summary(self):
        return dict(dataset=self.name, n=len(self.y), candidate_variables=len(self.cols),
                    positives=int(self.y.sum()), prevalence=round(100 * self.y.mean(), 2),
                    numeric=len(self.num_cols), categorical=len(self.cat_cols), outcome=self.outcome)


def read_table(path, reader, read_kwargs=None):
    kw = dict(read_kwargs or {})
    if reader == "stata":
        return pd.read_stata(path, convert_categoricals=False, **kw)
    if reader == "spss":
        return pd.read_spss(path, convert_categoricals=False, **kw)
    df = pd.read_csv(path, low_memory=False, **kw)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def apply_special_missing(X, spec):
    """Codebook non-response codes -> NaN. ``spec`` maps a column to a list of codes or to ">=N"
    (every value of at least N, e.g. DHS codes 9994-9999)."""
    for c, codes in (spec or {}).items():
        col = find_column(X, c)
        if col is None:
            continue
        if isinstance(codes, str) and codes.startswith(">="):
            v = pd.to_numeric(X[col], errors="coerce")
            X[col] = v.where(v < float(codes[2:]))
        else:
            X.loc[X[col].isin(codes), col] = np.nan
    return X


def find_column(df, name):
    """Case-insensitive column lookup (DHS recodes are lower case in Stata files, upper case elsewhere)."""
    if name is None:
        return None
    for c in df.columns:
        if c.lower() == str(name).lower():
            return c
    return None


def compare_characteristics(raw, kept, cols):
    """Characteristics of the analysed records versus all raw records."""
    out = []
    for c0 in cols or []:
        c = find_column(raw, c0)
        if c is None:
            continue
        a, b = pd.to_numeric(raw[c], errors="coerce"), pd.to_numeric(kept[c], errors="coerce")
        if a.nunique() > 12:
            out.append(dict(variable=c, level="mean", all_records=round(a.mean(), 3), analysed=round(b.mean(), 3)))
        else:
            pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
            for lev in pa.index.union(pb.index):
                out.append(dict(variable=c, level=lev, all_records=round(100 * pa.get(lev, 0), 1),
                                analysed=round(100 * pb.get(lev, 0), 1)))
    return pd.DataFrame(out)


def load_survey(name, cfg):
    """Load one survey as configured in ``datasets_config.DATASETS[name]``."""
    raw = read_table(cfg["path"], cfg["reader"], cfg.get("read_kwargs"))
    df = raw
    rule = cfg["target_rule"]
    flow = dict(dataset=name, raw_records=len(raw))
    if rule == "dhs_hw70":
        col = find_column(df, "hw70")
        v = pd.to_numeric(df[col], errors="coerce")
        flow["no_outcome_recorded"] = int(v.isna().sum())
        flow["special_codes_9996_9999"] = int((v >= 9996).sum())
        df = df[v.notna() & (v < 9996)].copy()
        y = (pd.to_numeric(df[col]) < -200).astype(int)
        outcome = "Child HAZ < -2 (HW70 < -200)"
    elif rule == "mics_haz2":
        c = find_column(df, "HAZ2")
        v = pd.to_numeric(df[c], errors="coerce")
        ok = v.notna()
        flow["no_outcome_recorded"] = int((~ok).sum())
        fc = find_column(df, "HAZFLAG")
        if fc is not None:
            flag = pd.to_numeric(df[fc], errors="coerce").fillna(0) == 1
            flow["flagged"] = int((ok & flag).sum())
            ok &= ~flag
        df = df[ok].copy()
        y = (pd.to_numeric(df[c]) < -2).astype(int)
        outcome = "Child HAZ < -2 (HAZ2)"
    elif rule == "column_equals":
        c = find_column(df, cfg["target_col"])
        y = (pd.to_numeric(df[c], errors="coerce") == cfg.get("target_value", 1)).astype(int)
        outcome = f"{cfg['target_col']} == {cfg.get('target_value', 1)}"
    elif rule == "ssgi_p1202a":
        c = find_column(df, "P1202A")
        v = pd.to_numeric(df[c], errors="coerce")
        flow["answer_not_1_or_2"] = int((~v.isin([1, 2])).sum())
        df = df[v.isin([1, 2])].copy()
        y = (pd.to_numeric(df[c]) == 1).astype(int)
        outcome = "Household KRS designation (P1202A = 1)"
        hh = find_column(df, cfg.get("household_col"))
        if hh is not None:
            vc = df[hh].value_counts()
            flow["households"] = int(len(vc))
            flow["households_with_more_than_one_record"] = int((vc > 1).sum())
    else:
        raise ValueError(f"Unknown target rule: {rule}")
    flow.update(analysis_n=len(df), positives=int(y.sum()), negatives=int((1 - y).sum()))
    gc, wc, rc = (find_column(df, cfg.get("group_col")), find_column(df, cfg.get("weight_col")),
                  find_column(df, cfg.get("region_col")))
    for key, found in (("group_col", gc), ("weight_col", wc), ("region_col", rc)):
        if cfg.get(key) is not None and found is None:
            raise KeyError(f"[{name}] {key} = {cfg[key]!r} is not a column of {cfg['path']}")
    if gc is not None:
        flow["clusters"] = int(df[gc].nunique())
    groups = df[gc].values if gc is not None else None
    weights = None
    if wc is not None:
        weights = pd.to_numeric(df[wc], errors="coerce").values * cfg.get("weight_scale", 1.0)
        if cfg.get("weight_normalise", True):  # survey weights rescaled to mean one
            weights = weights / np.nanmean(weights)
    region = df[rc].values if rc is not None else None
    compare = compare_characteristics(raw, df, cfg.get("compare_cols"))
    feats = cfg["features"]
    if feats is None:
        excl = set(cfg["leakage_exclude"]) | {cfg.get("group_col"), cfg.get("weight_col")}
        feats = [c for c in df.columns if c not in excl]
        print(f"[{name}] WARNING: no feature list given -> using {len(feats)} columns. "
              "Set DATASETS[...]['features'] explicitly to reproduce the paper.")
    excluded = {str(c).lower() for c in cfg["leakage_exclude"]}
    leak = [c for c in feats if str(c).lower() in excluded]
    assert not leak, f"Leakage variables in feature list: {leak}"
    missing = [c for c in feats if find_column(df, c) is None]
    if missing:
        raise KeyError(f"[{name}] candidate questions not found in {cfg['path']}: {missing}")
    X = df[[find_column(df, c) for c in feats]].copy()
    X.columns = list(feats)  # names as written in the configuration (e.g. upper-case DHS codes)
    X = apply_special_missing(X, cfg.get("special_missing"))
    cat = cfg["categorical"]
    if cat is None:  # heuristic: few distinct integer codes -> categorical (verify with the codebook)
        cat = [c for c in feats if X[c].nunique(dropna=True) <= 12]
    return SurveyData(name, X, y.values, groups, weights, cat, outcome, region=region, flow=flow,
                      compare=compare, cfg=cfg)


def drop_columns(data, cols):
    """Copy of a survey without the given candidate questions (case-insensitive)."""
    keep = [c for c in data.cols if c.lower() not in {x.lower() for x in cols}]
    return SurveyData(data.name, data.X[keep], data.y, data.groups, data.weights,
                      [c for c in data.cat_cols if c in keep], data.outcome, region=data.region,
                      flow=data.flow, cfg=data.cfg)


def make_synthetic(name, n, p, prevalence, n_inf, seed, frac_cat=0.6, miss=0.08, cluster_size=10):
    """Synthetic survey with categorical codes, nonlinear signal, a redundant copy, missingness and clusters."""
    r = np.random.default_rng(seed)
    X, latent = {}, np.zeros(n)
    n_cat = int(round(frac_cat * p))
    for j in range(p):
        nm = f"v{j + 1:02d}"
        informative = j < n_inf
        if j < n_cat:
            k = int(r.integers(2, 7))
            x = r.integers(0, k, n)
            if informative:
                latent += r.normal(0, 0.7, k)[x]
            X[nm] = x.astype(float)
        else:
            x = r.normal(size=n)
            if informative:
                latent += r.normal(0, 0.6) * x + 0.25 * (x ** 2 - 1)
            X[nm] = x
    X = pd.DataFrame(X)
    num_names = list(X.columns[n_cat:])
    if len(num_names) >= 2:  # redundant noisy copy of an informative numeric variable
        X[num_names[-1]] = X[num_names[0]] + r.normal(0, 0.3, n)
    lo, hi = -10.0, 10.0
    for _ in range(60):  # intercept giving the requested prevalence
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(latent + mid)))).mean() < prevalence else (lo, mid)
    y = r.binomial(1, 1 / (1 + np.exp(-(latent + mid))))
    X = X.mask(r.random(X.shape) < miss)
    groups = r.permutation(np.arange(n) // cluster_size)
    region = groups % 6  # six synthetic provinces
    weights = r.uniform(0.5, 2.0, n)
    cat_cols = list(X.columns[:n_cat])
    flow = dict(dataset=name, raw_records=n, analysis_n=n, positives=int(y.sum()), negatives=int(n - y.sum()))
    cfg = dict(drop_measures=list(X.columns[n_cat:n_cat + 2]), designation_fields=list(X.columns[:2]))
    return SurveyData(name, X, y, groups, weights, cat_cols, "synthetic", region=region, flow=flow, cfg=cfg)


def demo_surveys():
    """Three synthetic surveys shaped like DHS, MICS (no cluster id) and SSGI."""
    surveys = [make_synthetic("BDHS 2017-18", 900, 12, 0.366, 4, 1),
               make_synthetic("MICS 2022", 900, 10, 0.151, 3, 2),
               make_synthetic("SSGI 2024", 1500, 10, 0.090, 3, 3)]
    surveys[1].groups = None  # MICS analysis file has no cluster identifier
    return surveys


def describe_surveys(surveys, out_dir):
    """Table 2 (sample sizes, record flow) and Supplementary Table S1 inputs."""
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame([s.summary() for s in surveys]).to_csv(f"{out_dir}/table2_datasets.csv", index=False)
    flow = pd.DataFrame([s.flow for s in surveys])
    flow.to_csv(f"{out_dir}/table2_flow.csv", index=False)
    comp = [s.compare.assign(dataset=s.name) for s in surveys if s.compare is not None and len(s.compare)]
    if comp:
        pd.concat(comp).to_csv(f"{out_dir}/tableS1_cohort_comparison.csv", index=False)
    pd.DataFrame([dict(dataset=s.name, variable=c, type="categorical" if c in s.cat_cols else "numeric")
                  for s in surveys for c in s.cols]).to_csv(f"{out_dir}/tableS1_candidate_variables.csv", index=False)
    return flow
