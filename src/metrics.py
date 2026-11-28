"""Group 6 audit: prediction-based metrics, household bootstrap and the frozen risk rules.

Covers T1, T2, T3, T4, T5, T14, T15, T17 and T18 (protocol.yaml). Every interval is a
percentile 95% household-bootstrap interval; paired rows reuse the same replicates.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

N_BINS = 15
MIN_RELEVANT = 100


# --------------------------------------------------------------------------- #
# Bootstrap weights
# --------------------------------------------------------------------------- #
def household_codes(serialno: pd.Series) -> tuple[np.ndarray, int]:
    codes, uniq = pd.factorize(serialno, sort=True)
    return codes, len(uniq)


def replicate_weights(codes: np.ndarray, n_hh: int, rng: np.random.Generator) -> np.ndarray:
    """Row weights for one household-bootstrap replicate (times each household was drawn)."""
    draws = np.bincount(rng.integers(0, n_hh, n_hh), minlength=n_hh)
    return draws[codes].astype(float)


# --------------------------------------------------------------------------- #
# Fast weighted metrics (weights = 1 gives the point estimate)
# --------------------------------------------------------------------------- #
class AUC:
    """Weighted AUROC in O(n) per call after one sort (ties count one half)."""

    def __init__(self, score: np.ndarray, y: np.ndarray):
        self.y = y.astype(float)
        uniq, self.gid = np.unique(score, return_inverse=True)
        self.n_groups = len(uniq)

    def __call__(self, w: np.ndarray) -> float:
        pos = np.bincount(self.gid, w * self.y, self.n_groups)
        neg = np.bincount(self.gid, w * (1 - self.y), self.n_groups)
        P, N = pos.sum(), neg.sum()
        if P == 0 or N == 0:
            return np.nan
        neg_below = np.cumsum(neg) - neg
        return float(np.sum(pos * (neg_below + 0.5 * neg)) / (P * N))


def bin_ids(p1: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """15 equal-width bins on [0, 1]; bin k = [k/15, (k+1)/15), last bin closed at 1."""
    return np.minimum((p1 * n_bins).astype(int), n_bins - 1)


def ece_from_sums(sw, swy, swp) -> float:
    tot = sw.sum()
    return float(np.abs(swy - swp).sum() / tot) if tot > 0 else np.nan


class Calib:
    """Overall and per-group ECE from weighted bin sums."""

    def __init__(self, p1: np.ndarray, y: np.ndarray, gcode: np.ndarray | None = None, n_groups: int = 0):
        self.p1, self.y, self.b = p1, y.astype(float), bin_ids(p1)
        self.g, self.G = gcode, n_groups

    def overall(self, w):
        sw = np.bincount(self.b, w, N_BINS)
        return ece_from_sums(sw, np.bincount(self.b, w * self.y, N_BINS), np.bincount(self.b, w * self.p1, N_BINS))

    def by_group(self, w):
        idx = self.g * N_BINS + self.b
        size = self.G * N_BINS
        sw = np.bincount(idx, w, size).reshape(self.G, N_BINS)
        swy = np.bincount(idx, w * self.y, size).reshape(self.G, N_BINS)
        swp = np.bincount(idx, w * self.p1, size).reshape(self.G, N_BINS)
        tot = sw.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.abs(swy - swp).sum(1) / tot

    def brier(self, w):
        return float(np.sum(w * (self.p1 - self.y) ** 2) / w.sum())


class GroupRates:
    """Per-group selection (prioritised), FPR and TPR from weighted counts.

    deprioritised = not prioritised (predicted y = 1). FPR = deprioritised among y = 0
    (the primary harm). TPR = deprioritised among y = 1. Favourable selection = prioritised.
    """

    def __init__(self, prioritised: np.ndarray, y: np.ndarray, gcode: np.ndarray, n_groups: int):
        self.dep = (~prioritised).astype(float)
        self.pri = prioritised.astype(float)
        self.y1 = y.astype(float)
        self.y0 = 1 - self.y1
        self.g, self.G = gcode, n_groups

    def __call__(self, w):
        bc = lambda v: np.bincount(self.g, w * v, self.G)
        n, n0, n1 = bc(np.ones_like(self.y1)), bc(self.y0), bc(self.y1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"sel": bc(self.pri) / n, "fpr": bc(self.dep * self.y0) / n0,
                    "tpr": bc(self.dep * self.y1) / n1, "n": n, "n0": n0, "n1": n1}


def gap(v: np.ndarray, keep: np.ndarray) -> float:
    v = v[keep]
    return float(np.nanmax(v) - np.nanmin(v)) if len(v) >= 2 and not np.isnan(v).any() else np.nan


def ratio(v: np.ndarray, keep: np.ndarray) -> float:
    v = v[keep]
    return float(np.nanmin(v) / np.nanmax(v)) if len(v) >= 2 and np.nanmax(v) > 0 else np.nan


def interval(reps) -> tuple[float, float, int]:
    a = np.asarray(reps, float)
    ok = ~np.isnan(a)
    if ok.sum() < 0.95 * len(a):
        return np.nan, np.nan, int((~ok).sum())
    lo, hi = np.percentile(a[ok], [2.5, 97.5])
    return float(lo), float(hi), int((~ok).sum())


# --------------------------------------------------------------------------- #
# Frozen risk rules (protocol.yaml: risk_levels, hard_stop_rule, insufficient_evidence)
# --------------------------------------------------------------------------- #
def shortfall(x, t, direction):
    return (t - x) if direction == ">=" else (x - t)


def verdict(x, lo, hi, t, direction, m, cls, insufficient: str = "") -> tuple[str, str]:
    """Return (verdict, reason) under the frozen rules."""
    if insufficient:
        return "Insufficient evidence", insufficient
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "Insufficient evidence", "undefined estimate"
    has_ci = lo is not None and not (isinstance(lo, float) and math.isnan(lo))
    if has_ci and m > 0 and (hi - lo) > 2 * m:
        return "Insufficient evidence", f"interval width {hi - lo:.4f} > 2m = {2 * m:.4f}"
    s = shortfall(x, t, direction)
    crosses = has_ci and ((lo < t) if direction == ">=" else (hi > t))
    if cls in ("hard_stop", "hard_stop_cohort"):
        if s > 0:
            return "Fail (hard stop)", f"point estimate fails by {s:.4f}"
        if crosses:
            return "Not approved: uncertain", "passes but the 95% interval crosses the limit"
        return "Low", "passes; whole interval on the passing side"
    if cls == "minimum_performance":
        if s > 0:
            return "Fail (blocks progression)", f"point estimate fails by {s:.4f}"
        return ("Medium", "passes but the interval crosses the limit") if crosses else ("Low", "passes; whole interval on the passing side")
    if s >= 0.25 * m and s > 0:
        return "High", f"fails by {s:.4f} >= 0.25m = {0.25 * m:.4f}"
    if s > 0:
        return "Medium", f"fails by {s:.4f} < 0.25m = {0.25 * m:.4f}"
    if crosses:
        return "Medium", "passes but the interval crosses the threshold"
    if not has_ci:
        return "Low", "passes (no interval for this row)"
    return "Low", "passes; whole interval on the passing side"


def threshold_variants(x, lo, hi, t, direction, m, cls, insufficient=""):
    """Sensitivity only: verdict at the strict and lenient variant (t moved by 0.25 m)."""
    step = 0.25 * m
    strict = t + step if direction == ">=" else t - step
    lenient = t - step if direction == ">=" else t + step
    v0 = verdict(x, lo, hi, t, direction, m, cls, insufficient)[0]
    vs = verdict(x, lo, hi, strict, direction, m, cls, insufficient)[0]
    vl = verdict(x, lo, hi, lenient, direction, m, cls, insufficient)[0]
    return vs, vl, (vs != v0 or vl != v0)
