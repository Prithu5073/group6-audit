"""Group 6 audit: robustness, reliability, explainability, privacy and shift-detection modules.

Rules come from config/protocol.yaml (sections robustness, reliability, explainability,
privacy, shift). Every function is deterministic given its seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import audit_lib as A
import metrics as Q
import modeling as M

NUM_RANGES = {"AGEP": (17, 99), "WKHP": (1, 99)}
PROXIES = ["RELP", "MAR", "OCCP", "POBP"]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def score_locked(kind, art, X, vocab, c_star):
    return M.score(kind, art["model"], art["platt"], X, vocab, c_star)


def household_boot_mean(values: np.ndarray, serialno: pd.Series, B: int, seed) -> tuple[float, float]:
    """95% household-bootstrap interval of the mean of per-person values."""
    codes, n_hh = Q.household_codes(serialno)
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    out = np.empty(B)
    for b in range(B):
        w = Q.replicate_weights(codes, n_hh, rng)
        out[b] = np.sum(w * v) / w.sum()
    lo, hi, _ = Q.interval(out)
    return lo, hi


def sample_households(serialno: pd.Series, target_persons: int, rng) -> np.ndarray:
    """Boolean mask of whole households, drawn in random order until target_persons is reached."""
    hh = pd.Series(serialno).unique()
    hh = hh[rng.permutation(len(hh))]
    sizes = pd.Series(serialno).value_counts()
    cum = np.cumsum(sizes.loc[hh].to_numpy())
    chosen = set(hh[: int(np.searchsorted(cum, target_persons)) + 1])
    return pd.Series(serialno).isin(chosen).to_numpy()


# --------------------------------------------------------------------------- #
# Robustness (T8, T9)
# --------------------------------------------------------------------------- #
class Perturber:
    def __init__(self, X_train: pd.DataFrame, occp_major_2018: dict):
        self.freq = {c: X_train[c].value_counts(normalize=True) for c in A.CATEGORICAL}
        self.fill = {c: (float(X_train[c].median()) if c in A.NUMERIC else X_train[c].mode().iloc[0]) for c in A.FEATURES}
        self.major = occp_major_2018                       # OCCP code (str) -> major group

    def conditions(self):
        yield ("numeric_noise", "AGEP+WKHP")
        for f in A.CATEGORICAL:
            yield ("categorical_substitution", f)
        for f in A.FEATURES:
            yield ("missing_then_impute", f)

    def _substitute(self, field, cur, rng):
        new = cur.copy()
        for v in pd.unique(cur):
            pos = np.where(cur == v)[0]
            if field == "SCHL":
                k = int(v)
                step = rng.choice([-1, 1], size=len(pos))
                cand = k + step
                cand = np.where((cand < 1) | (cand > 24), k - step, cand)
                new[pos] = cand.astype(int).astype(str)
                continue
            fr = self.freq[field]
            if field == "OCCP":
                same = [c for c in fr.index if self.major.get(c) == self.major.get(v) and c != v]
                fr = fr.loc[same] if same else fr.drop(v, errors="ignore")
            else:
                fr = fr.drop(v, errors="ignore")
            new[pos] = rng.choice(fr.index.to_numpy(), size=len(pos), p=(fr / fr.sum()).to_numpy())
        return new

    def apply(self, X: pd.DataFrame, cond: str, field: str, rng) -> pd.DataFrame:
        Xp, n = X.copy(), len(X)
        if cond == "numeric_noise":
            for c, (lo, hi) in NUM_RANGES.items():
                e = rng.normal(0.0, 0.05, n)
                Xp[c] = np.clip(np.round(X[c].to_numpy() * (1 + e)), lo, hi)
        elif cond == "categorical_substitution":
            idx = rng.choice(n, size=int(round(0.02 * n)), replace=False)
            col = X[field].to_numpy(dtype=object).copy()
            col[idx] = self._substitute(field, col[idx], rng)
            Xp[field] = col
        elif cond == "missing_then_impute":
            idx = rng.choice(n, size=int(round(0.05 * n)), replace=False)
            col = X[field].to_numpy(dtype=object if field in A.CATEGORICAL else float).copy()
            col[idx] = self.fill[field]
            Xp[field] = col
        return Xp


def robustness(kind, art, X, y, meta, vocab, c_star, perturber, seeds, B, boot_seed):
    clean = score_locked(kind, art, X, vocab, c_star)
    pri0 = clean["prioritised"].to_numpy()
    correct0 = ((~pri0).astype(int) == y)
    cond_rows, per_person = [], {}
    for cond, field in perturber.conditions():
        flips, dcorr, harm = [], [], []
        for s in seeds:
            Xp = perturber.apply(X, cond, field, np.random.default_rng(s))
            pri = score_locked(kind, art, Xp, vocab, c_star)["prioritised"].to_numpy()
            flips.append(pri != pri0)
            dcorr.append(correct0.astype(int) - ((~pri).astype(int) == y).astype(int))
            harm.append(pri0 & ~pri & (y == 0))
        flip_i, drop_i, harm_i = (np.mean(a, axis=0) for a in (flips, dcorr, harm))
        key = f"{cond}:{field}"
        per_person[key] = (drop_i, flip_i, harm_i)
        cond_rows.append({"condition": cond, "field": field, "accuracy_drop": drop_i.mean(), "flip_rate": flip_i.mean(),
                          "harmful_flip_rate_y0": harm_i[y == 0].mean(), "draws": len(seeds)})
    cond_df = pd.DataFrame(cond_rows)
    out = {"conditions": cond_df}
    for metric, col in [("T8", "accuracy_drop"), ("T9", "flip_rate")]:
        worst = cond_df.loc[cond_df[col].idxmax()]
        key = f"{worst['condition']}:{worst['field']}"
        vals = per_person[key][0 if metric == "T8" else 1]
        lo, hi = household_boot_mean(vals, meta["SERIALNO"], B, boot_seed)
        out[metric] = {"worst_condition": key, "estimate": float(vals.mean()), "ci_low": lo, "ci_high": hi}
        g = pd.DataFrame({"group": meta["SEX_x_RACE"].to_numpy(), "flip": per_person[key][1],
                          "harm": per_person[key][2], "y": y})
        tab = g.groupby("group").agg(n=("flip", "size"), flip_rate=("flip", "mean"))
        tab["harmful_flips_per_1000_y0"] = 1000 * g[g["y"] == 0].groupby("group")["harm"].mean()
        out[f"{metric}_groups"] = tab.reset_index().assign(worst_condition=key)
    out["clean_accuracy"] = float(correct0.mean())
    return out


# --------------------------------------------------------------------------- #
# Reliability (T10, T11) and retrained models for T6
# --------------------------------------------------------------------------- #
def train_resample_index(serialno: pd.Series, seed) -> np.ndarray:
    codes, n_hh = Q.household_codes(serialno)
    rng = np.random.default_rng(seed)
    counts = np.bincount(rng.integers(0, n_hh, n_hh), minlength=n_hh)
    return np.repeat(np.arange(len(codes)), counts[codes])


def fit_calibrate_cut(kind, params, data, vocab, P, seed=0, sample_idx=None):
    model = M.fit_final(kind, params, data["Xtr"], data["ytr"], vocab, P, seed=seed, sample_idx=sample_idx)
    platt = M.Platt().fit(M.raw_logit(kind, model, M.model_input(kind, data["Xca"], vocab)), data["yca"])
    s_th = 1 - platt.p1(M.raw_logit(kind, model, M.model_input(kind, data["Xth"], vocab)))
    cut = M.locked_cutoff(s_th, data["rid_th"], P["operating_rule"]["capacity"])
    return {"model": model, "platt": platt}, cut["c_star"]


# --------------------------------------------------------------------------- #
# Explainability (T6, T7)
# --------------------------------------------------------------------------- #
def shap_per_feature(kind, art, X_eval, X_background, vocab) -> np.ndarray:
    """Signed SHAP contribution per person and original feature on the log-odds scale."""
    import shap
    model = art["model"]
    if kind == "GBM":
        ex = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        sv = ex.shap_values(A.to_lgbm_frame(X_eval, vocab))
        sv = sv[1] if isinstance(sv, list) else sv
        return np.asarray(sv)
    enc, clf = model.named_steps["enc"], model.named_steps["clf"]
    Xe = enc.transform(X_eval)
    Xe = Xe.toarray() if hasattr(Xe, "toarray") else Xe
    Xb = enc.transform(X_background)
    Xb = Xb.toarray() if hasattr(Xb, "toarray") else Xb
    ex = shap.LinearExplainer(clf, shap.maskers.Independent(Xb, max_samples=len(Xb)))
    sv = ex(Xe).values
    names = enc.get_feature_names_out()
    out = np.zeros((len(X_eval), len(A.FEATURES)))
    for j, f in enumerate(A.FEATURES):
        cols = [i for i, nm in enumerate(names) if nm == f"num__{f}" or nm.startswith(f"cat__{f}_")]
        out[:, j] = sv[:, cols].sum(axis=1)
    return out


def importance(phi: np.ndarray) -> np.ndarray:
    return np.abs(phi).mean(axis=0)


def proxy_share(phi: np.ndarray) -> tuple[float, str]:
    imp = importance(phi)
    shares = {f: imp[A.FEATURES.index(f)] / imp.sum() for f in PROXIES}
    f = max(shares, key=shares.get)
    return float(shares[f]), f


def kendall_pairs(importances: list[np.ndarray]) -> pd.DataFrame:
    from scipy.stats import kendalltau
    rows = []
    for i in range(len(importances)):
        for j in range(i + 1, len(importances)):
            tau = kendalltau(importances[i], importances[j], variant="b").statistic
            rows.append({"model_i": i, "model_j": j, "tau_b": float(tau)})
    return pd.DataFrame(rows)


def proxy_predictability(Xtr, Xte, a_tr, a_te, vocab, multiclass: bool, B, seed, serialno_te):
    from lightgbm import LGBMClassifier
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=0, verbose=-1)
    clf.fit(A.to_lgbm_frame(Xtr, vocab), a_tr)
    proba = clf.predict_proba(A.to_lgbm_frame(Xte, vocab))
    classes = list(clf.classes_)
    aucs = [Q.AUC(proba[:, k], (a_te == c).astype(int)) for k, c in enumerate(classes)] if multiclass \
        else [Q.AUC(proba[:, 1], (a_te == classes[1]).astype(int))]
    stat = lambda w: float(np.mean([a(w) for a in aucs]))
    point = stat(np.ones(len(a_te)))
    codes, n_hh = Q.household_codes(serialno_te)
    rng = np.random.default_rng(seed)
    reps = [stat(Q.replicate_weights(codes, n_hh, rng)) for _ in range(B)]
    lo, hi, _ = Q.interval(reps)
    return point, lo, hi


# --------------------------------------------------------------------------- #
# Privacy (T12, T13)
# --------------------------------------------------------------------------- #
def membership_attack(pred_ca: pd.DataFrame, n_each: int, seed, B):
    """Loss-threshold attack on the calibrated probability of the true label."""
    rng = np.random.default_rng(seed)
    p_true = np.where(pred_ca["y"].to_numpy() == 1, pred_ca["p1"], 1 - pred_ca["p1"])
    loss = -np.log(np.clip(p_true, 1e-12, 1.0))
    df = pred_ca.assign(loss=loss)
    sets = {}
    for label, split in [("member", "train"), ("non_member", "test")]:
        sub = df[df["split"] == split]
        sub = sub[sample_households(sub["SERIALNO"], n_each, rng)]
        hh = sub["SERIALNO"].unique()
        cal_hh = set(hh[rng.permutation(len(hh))][: len(hh) // 2])
        sets[label] = {"cal": sub[sub["SERIALNO"].isin(cal_hh)], "test": sub[~sub["SERIALNO"].isin(cal_hh)]}
    for part in ["cal", "test"]:                    # equal members and non-members in each part
        k = min(len(sets["member"][part]), len(sets["non_member"][part]))
        for label in sets:
            s = sets[label][part]
            sets[label][part] = s.iloc[np.sort(rng.choice(len(s), k, replace=False))]
    tau = float(np.quantile(sets["non_member"]["cal"]["loss"], 0.01))     # 1% FPR on calibration non-members
    test = pd.concat([sets["member"]["test"].assign(member=1), sets["non_member"]["test"].assign(member=0)], ignore_index=True)
    m = test["member"].to_numpy()
    flag = (test["loss"].to_numpy() <= tau)
    auc = Q.AUC(-test["loss"].to_numpy(), m)
    stats = lambda w: (auc(w), np.sum(w * flag * m) / np.sum(w * m), np.sum(w * flag * (1 - m)) / np.sum(w * (1 - m)))
    pt = stats(np.ones(len(test)))
    codes, n_hh = Q.household_codes(test["SERIALNO"])
    reps = np.array([stats(Q.replicate_weights(codes, n_hh, rng)) for _ in range(B)])
    ci = [Q.interval(reps[:, i])[:2] for i in range(3)]
    return {"auc": pt[0], "auc_ci": ci[0], "tpr": pt[1], "tpr_ci": ci[1], "fpr_attained": pt[2], "fpr_ci": ci[2],
            "loss_cutoff": tau, "n_member_test": int(m.sum()), "n_non_member_test": int((1 - m).sum()),
            "n_member_cal": len(sets["member"]["cal"]), "n_non_member_cal": len(sets["non_member"]["cal"]),
            "true_positives": int((flag & (m == 1)).sum()), "false_positives": int((flag & (m == 0)).sum()),
            "member_mean_loss": float(test.loc[m == 1, "loss"].mean()), "non_member_mean_loss": float(test.loc[m == 0, "loss"].mean())}


# --------------------------------------------------------------------------- #
# Shift detection (reported; no frozen threshold)
# --------------------------------------------------------------------------- #
def domain_classifier(X_ref, sn_ref, X_tgt, sn_tgt, seed, B):
    from lightgbm import LGBMClassifier
    rng = np.random.default_rng(seed)
    n = min(len(X_ref), len(X_tgt))
    parts = []
    for X, sn, lab in [(X_ref, sn_ref, 0), (X_tgt, sn_tgt, 1)]:
        keep = sample_households(sn, n, rng) if len(X) > n else np.ones(len(X), bool)
        Xk, snk = X[keep].reset_index(drop=True), pd.Series(sn)[keep].reset_index(drop=True)
        hh = snk.unique()
        tr_hh = set(hh[rng.permutation(len(hh))][: len(hh) // 2])
        parts.append((Xk, snk, lab, snk.isin(tr_hh).to_numpy()))
    vocab = {c: sorted(set(parts[0][0][c].dropna()) | set(parts[1][0][c].dropna())) for c in A.CATEGORICAL}
    Xall = pd.concat([p[0] for p in parts], ignore_index=True)
    y = np.concatenate([np.full(len(p[0]), p[2]) for p in parts])
    tr = np.concatenate([p[3] for p in parts])
    sn = pd.concat([p[1].astype(str) + f"_{p[2]}" for p in parts], ignore_index=True)
    Z = A.to_lgbm_frame(Xall, vocab)
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=0, verbose=-1).fit(Z[tr], y[tr])
    score = clf.predict_proba(Z[~tr])[:, 1]
    auc = Q.AUC(score, y[~tr])
    codes, n_hh = Q.household_codes(sn[~tr])
    reps = [auc(Q.replicate_weights(codes, n_hh, rng)) for _ in range(B)]
    lo, hi, _ = Q.interval(reps)
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=A.FEATURES)
    return {"domain_auc": auc(np.ones((~tr).sum())), "ci_low": lo, "ci_high": hi, "n_per_side": n,
            "top_features_by_gain": ", ".join(imp.sort_values(ascending=False).index[:3])}


def univariate_shift(X_ref, X_tgt, alpha_family):
    from scipy.stats import chi2_contingency, ks_2samp
    rows = []
    for f in A.FEATURES:
        if f in A.NUMERIC:
            r = ks_2samp(X_ref[f].dropna(), X_tgt[f].dropna())
            rows.append({"feature": f, "test": "KS", "effect": float(r.statistic), "effect_name": "KS D", "p_value": float(r.pvalue)})
        else:
            a = X_ref[f].fillna("__missing__").value_counts()
            b = X_tgt[f].fillna("__missing__").value_counts()
            tab = pd.concat([a, b], axis=1).fillna(0).to_numpy()
            tvd = 0.5 * np.abs(tab[:, 0] / tab[:, 0].sum() - tab[:, 1] / tab[:, 1].sum()).sum()
            p = float(chi2_contingency(tab)[1])
            rows.append({"feature": f, "test": "chi-square", "effect": float(tvd), "effect_name": "total variation distance", "p_value": p})
    out = pd.DataFrame(rows)
    out["bonferroni_alpha"] = alpha_family
    out["significant"] = out["p_value"] < alpha_family
    return out
