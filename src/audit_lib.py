"""Group 6 audit library (Ethical AI final project).

Shared, versioned code for every notebook step. Notebooks import this file from
Drive (group6-audit/src/audit_lib.py) so that every step uses identical logic.

Sections
    1. Paths, protocol loading and the freeze guard
    2. Cohort loading (Folktables ACSIncome filter) with checksum verification
    3. Feature specifications: primary and common-feature (crosswalks applied)
    4. Encoders fitted on the training split only, with unknown-level counts
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 1. Paths, protocol loading and the freeze guard
# --------------------------------------------------------------------------- #
FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP"]
NUMERIC = ["AGEP", "WKHP"]
CATEGORICAL = ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP"]
STATE_FIPS = {"CA": "06", "TX": "48", "NY": "36"}


def project_dirs(project: str) -> dict:
    dirs = {k: os.path.join(project, k) for k in
            ["data", "outputs", "splits", "config", "src", "models", "predictions"]}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_protocol(dirs: dict) -> dict:
    import yaml
    with open(os.path.join(dirs["config"], "protocol.yaml")) as f:
        return yaml.safe_load(f)


class FreezeError(RuntimeError):
    """Raised when a step that needs the frozen, committed protocol runs without it."""


def assert_frozen(dirs: dict, need_commit: bool = True) -> dict:
    """Stop unless protocol.yaml is unchanged since the freeze and (optionally) committed.

    Returns the freeze record. Call this at the top of every step that selects the
    threshold or scores the California test set or a shift cohort.
    """
    proto = os.path.join(dirs["config"], "protocol.yaml")
    freeze = os.path.join(dirs["config"], "protocol_freeze.json")
    if not os.path.exists(freeze):
        raise FreezeError("protocol_freeze.json is missing: run Step 2 first.")
    with open(freeze) as f:
        rec = json.load(f)
    now = sha256_of(proto)
    if now != rec["protocol_sha256"]:
        raise FreezeError(
            f"protocol.yaml changed after the freeze (frozen {rec['protocol_sha256'][:12]}, "
            f"now {now[:12]}). Any run with a changed protocol is exploratory.")
    if need_commit:
        commit_file = os.path.join(dirs["config"], "COMMIT.txt")
        if not os.path.exists(commit_file):
            raise FreezeError("config/COMMIT.txt is missing: commit Amendment 1 and record the hash first.")
        txt = open(commit_file).read()
        m = re.search(r"\b([0-9a-f]{7,40})\b", txt)
        if not m:
            raise FreezeError("config/COMMIT.txt does not contain a git commit hash.")
        rec["commit_hash"] = m.group(1)
    return rec


# --------------------------------------------------------------------------- #
# 2. Cohort loading
# --------------------------------------------------------------------------- #
def acs_income_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Exactly the Folktables adult_filter used by ACSIncome."""
    return df[(df["AGEP"] > 16) & (df["PINCP"] > 100) & (df["WKHP"] > 0) & (df["PWGTP"] >= 1)].copy()


def race_group(rac1p: pd.Series) -> pd.Series:
    """Five frozen groups: White alone; Black alone; Asian alone; Other single race; Two or More."""
    mapping = {1: "White", 2: "Black", 6: "Asian", 9: "Two+"}
    return rac1p.map(mapping).fillna("Other single").where(rac1p.notna())


def person_file(data_dir: str, state: str, year: int) -> str:
    folder = os.path.join(data_dir, "acs", str(year), "1-Year")
    keys = (f"_p{STATE_FIPS[state]}.csv", f"p{state.lower()}.csv")
    hits = [f for f in glob.glob(os.path.join(folder, "*.csv"))
            if os.path.basename(f).lower().endswith(keys)]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one person file for {state} {year} in {folder}, found {hits}")
    return hits[0]


def load_cohort(dirs: dict, name: str, state: str, year: int, expected_sha: str | None = None,
                download_if_missing: bool = True) -> pd.DataFrame:
    """Load one cohort from the Drive cache (downloading once if missing) and apply the filter."""
    try:
        path = person_file(dirs["data"], state, year)
    except FileNotFoundError:
        if not download_if_missing:
            raise
        from folktables import ACSDataSource
        ACSDataSource(survey_year=str(year), horizon="1-Year", survey="person",
                      root_dir=os.path.join(dirs["data"], "acs")).get_data(states=[state], download=True)
        path = person_file(dirs["data"], state, year)
    if expected_sha is not None:
        got = sha256_of(path)
        if got != expected_sha:
            raise RuntimeError(f"{name}: file checksum {got[:12]} differs from the Step 1 record {expected_sha[:12]}")
    usecols = lambda c: c in {"SERIALNO", "SPORDER", "AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP",
                              "RELP", "RELSHIPP", "WKHP", "SEX", "RAC1P", "PINCP", "PWGTP"}
    raw = pd.read_csv(path, usecols=usecols, dtype={"SERIALNO": str}, low_memory=False)
    for col in raw.columns.drop("SERIALNO"):          # some older files mix blanks and numbers
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    df = acs_income_filter(raw)
    df["y"] = (df["PINCP"] > 50_000).astype(int)
    df["RACE_GRP"] = race_group(df["RAC1P"])
    df["SEX_LBL"] = df["SEX"].map({1: "Male", 2: "Female"})
    df["SEX_x_RACE"] = df["SEX_LBL"] + " × " + df["RACE_GRP"]
    df["record_id"] = df["SERIALNO"] + "_" + df["SPORDER"].astype(int).astype(str).str.zfill(2)
    df["cohort"] = name
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Feature specifications
# --------------------------------------------------------------------------- #
def relshipp_to_relp(crosswalk: pd.DataFrame) -> dict:
    cw = crosswalk.dropna(subset=["RELSHIPP", "RELP"])
    return {int(a): int(b) for a, b in zip(cw["RELSHIPP"], cw["RELP"])}


def build_spec(df: pd.DataFrame, spec: str, year: int, crosswalk: pd.DataFrame,
               occp_major: pd.DataFrame, valid_2018_occp: set) -> pd.DataFrame:
    """Return the eight model features for one cohort under 'primary' or 'common_feature'.

    primary         detailed OCCP (2018 code scheme); OCCP codes absent from the 2018
                    dictionary become missing (unknown); RELP from RELSHIPP via the crosswalk.
    common_feature  OCCP replaced by its occupation major group (three-letter prefix of the
                    year's own dictionary label); RELP 11 (roomer/boarder) merged into
                    12 (housemate/roommate) in every cohort.
    """
    X = pd.DataFrame(index=df.index)
    for c in ["AGEP", "WKHP", "COW", "SCHL", "MAR", "POBP"]:
        X[c] = df[c]
    if "RELP" in df.columns and df["RELP"].notna().any():
        X["RELP"] = df["RELP"]
    else:
        X["RELP"] = df["RELSHIPP"].map(relshipp_to_relp(crosswalk))
    if spec == "primary":
        X["OCCP"] = df["OCCP"].where(df["OCCP"].isin(valid_2018_occp))
    elif spec == "common_feature":
        groups = occp_major[occp_major["year"] == year]
        X["OCCP"] = df["OCCP"].map(dict(zip(groups["OCCP"], groups["major_group"])))
        X["RELP"] = X["RELP"].replace({11: 12})
    else:
        raise ValueError(spec)
    for c in CATEGORICAL:                       # categories as strings, missing stays missing
        X[c] = X[c].map(lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) else str(v))
    for c in NUMERIC:
        X[c] = X[c].astype(float)
    return X[FEATURES]


# --------------------------------------------------------------------------- #
# 4. Encoders fitted on training data only
# --------------------------------------------------------------------------- #
def fit_vocab(X_train: pd.DataFrame) -> dict:
    """Category vocabulary per categorical feature, from the training split only."""
    return {c: sorted(X_train[c].dropna().unique().tolist()) for c in CATEGORICAL}


def unknown_level_counts(X: pd.DataFrame, vocab: dict) -> dict:
    out = {}
    for c in CATEGORICAL:
        known = set(vocab[c])
        miss = X[c].isna()
        unseen = ~miss & ~X[c].isin(known)
        out[c] = {"missing_after_mapping": int(miss.sum()), "unseen_in_training": int(unseen.sum()),
                  "share_unknown": round(float((miss | unseen).mean()), 5)}
    return out


def to_lgbm_frame(X: pd.DataFrame, vocab: dict) -> pd.DataFrame:
    """LightGBM input: categoricals as pandas Categorical with the training vocabulary.

    Values outside the training vocabulary (or missing) become NaN, which LightGBM
    routes through its missing-value branch: unknown levels are never silently
    reassigned to a known category.
    """
    Z = X.copy()
    for c in CATEGORICAL:
        Z[c] = pd.Categorical(Z[c], categories=vocab[c])
    return Z


def make_lr_encoder(vocab: dict):
    """One-hot (training vocabulary; unknown -> all zeros) + standardised numerics."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    cats = [vocab[c] for c in CATEGORICAL]
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="__missing__"),
                              OneHotEncoder(categories=[c + ["__missing__"] for c in cats],
                                            handle_unknown="ignore", sparse_output=True)), CATEGORICAL),
    ])
