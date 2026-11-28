"""Group 6 audit: model development, calibration, the locked cutoff and one-time scoring.

Every rule here comes from config/protocol.yaml (sections models, operating_rule).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import numpy as np
import pandas as pd

import audit_lib as A


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
def load_prepared(dirs: dict, freeze: dict, names) -> dict:
    """Load prepared cohorts and verify each file against the freeze record."""
    out = {}
    for name in names:
        path = os.path.join(dirs["data"], "prepared", f"{name}.pkl")
        got = A.sha256_of(path)
        if got != freeze["prepared_data_sha256"][name]:
            raise A.FreezeError(f"{name}: prepared data changed since the freeze ({got[:12]})")
        out[name] = pd.read_pickle(path)
    return out


def features(df: pd.DataFrame, spec: str) -> pd.DataFrame:
    X = df[[f"{spec}__{f}" for f in A.FEATURES]].copy()
    X.columns = A.FEATURES
    return X


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
def make_lr(vocab: dict, C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    return Pipeline([("enc", A.make_lr_encoder(vocab)),
                     ("clf", LogisticRegression(C=C, solver="lbfgs", max_iter=3000))])


def make_gbm(params: dict, fixed: dict, seed: int):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**fixed, **params, random_state=seed, n_jobs=-1)


def model_input(kind: str, X: pd.DataFrame, vocab: dict):
    return A.to_lgbm_frame(X, vocab) if kind == "GBM" else X


def raw_logit(kind: str, model, Xin) -> np.ndarray:
    """Model log-odds of y = 1 (input to Platt calibration)."""
    if kind == "GBM":
        return model.predict(Xin, raw_score=True)
    return model.decision_function(Xin)


def grid(spec_grid: dict) -> list[dict]:
    keys = list(spec_grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(spec_grid[k] for k in keys))]


def tune(kind: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, vocab: dict,
         P: dict, n_splits: int = 3, log=print) -> pd.DataFrame:
    """Grouped K-fold CV on the training split; criterion = mean log-loss."""
    from sklearn.metrics import log_loss
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    cfg = P["models"][kind]
    rows = []
    for i, params in enumerate(grid(cfg["grid"])):
        t0, losses = time.time(), []
        for tr, va in folds:
            if kind == "GBM":
                m = make_gbm(params, cfg["fixed"], seed=0)
            else:
                m = make_lr(vocab, **params)
            m.fit(model_input(kind, X.iloc[tr], vocab), y[tr])
            p = m.predict_proba(model_input(kind, X.iloc[va], vocab))[:, 1]
            losses.append(log_loss(y[va], np.clip(p, 1e-7, 1 - 1e-7)))
        rows.append({"order": i, **params, "cv_log_loss": float(np.mean(losses)),
                     "fold_log_losses": [round(v, 6) for v in losses], "seconds": round(time.time() - t0, 1)})
        log(f"  {kind} {params} -> log-loss {np.mean(losses):.5f} ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows)
    best = res["cv_log_loss"].min()
    res["selected"] = False
    res.loc[res.index[res["cv_log_loss"] == best][0], "selected"] = True   # ties -> first listed
    return res


def fit_final(kind: str, params: dict, X, y, vocab: dict, P: dict, seed: int = 0, sample_idx=None):
    if sample_idx is not None:
        X, y = X.iloc[sample_idx], y[sample_idx]
    m = make_gbm(params, P["models"]["GBM"]["fixed"], seed) if kind == "GBM" else make_lr(vocab, **params)
    return m.fit(model_input(kind, X, vocab), y)


# --------------------------------------------------------------------------- #
# Platt calibration and the locked cutoff
# --------------------------------------------------------------------------- #
class Platt:
    """p1 = sigmoid(a * logit + b), fitted by (practically) unpenalised logistic regression."""

    def fit(self, z: np.ndarray, y: np.ndarray):
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z.reshape(-1, 1), y)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def p1(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * z + self.b)))


def locked_cutoff(s: np.ndarray, record_id: np.ndarray, capacity: float) -> dict:
    """c* = s of the person at position ceil(capacity * n) after sorting by s desc, record_id asc."""
    order = np.lexsort((record_id, -s))         # last key is primary: -s ascending = s descending
    k = math.ceil(capacity * len(s))
    c_star = float(s[order[k - 1]])
    q = float(np.mean(s >= c_star))
    return {"c_star": c_star, "position": k, "n": int(len(s)), "q_on_threshold_split": q,
            "ties_at_cutoff": int(np.sum(s == c_star))}


def quota_prioritised(s: np.ndarray, record_id: np.ndarray, capacity: float) -> np.ndarray:
    """Sensitivity rule only: exactly ceil(capacity * n) prioritised in this cohort, ties by record_id."""
    order = np.lexsort((record_id, -s))
    out = np.zeros(len(s), dtype=bool)
    out[order[: math.ceil(capacity * len(s))]] = True
    return out


def score(kind: str, model, platt: Platt, X: pd.DataFrame, vocab: dict, c_star: float) -> pd.DataFrame:
    z = raw_logit(kind, model, model_input(kind, X, vocab))
    p1 = platt.p1(z)
    s = 1.0 - p1
    return pd.DataFrame({"logit": z, "p1": p1, "s": s, "prioritised": s >= c_star}, index=X.index)
