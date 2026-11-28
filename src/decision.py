"""Group 6 audit: documentation gate (T16), frozen decision rules and sensitivity appendix."""
from __future__ import annotations

import datetime
import json

import numpy as np
import pandas as pd

import metrics as Q

HARD_CA = ["T5", "T17", "T12", "T13"]
OTHER_DIMS = ["T2", "T3", "T6", "T8", "T9", "T10", "T11"]


# --------------------------------------------------------------------------- #
# T16 documentation gate
# --------------------------------------------------------------------------- #
def checklist(docs: dict, required: dict, signed_by: list, required_signers: list) -> pd.DataFrame:
    rows = []
    for doc, fields in required.items():
        for f in fields:
            val = docs.get(doc, {}).get(f, "")
            rows.append({"document": doc, "field": f, "complete": bool(str(val).strip())})
    for name in required_signers:
        rows.append({"document": "sign-off", "field": name, "complete": name in signed_by})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Decision rules (protocol.yaml decision_rules, applied in order)
# --------------------------------------------------------------------------- #
def decide(card: pd.DataFrame, model: str, t16_complete: bool, verdict_col: str = "verdict") -> dict:
    """Apply the nine frozen rules to one model's verdict-bearing rows."""
    v = card[(card["role"] == "verdict") & (card["model"] == model)]
    cite = lambda d: d["row_id"].tolist()
    rec = {"model": model, "rules": [], "blocked_cohorts": {}, "investigations": [], "conditions": []}

    def add(rule, outcome, rows=None, note=""):
        rec["rules"].append({"rule": rule, "outcome": outcome, "rows": rows or [], "note": note})

    # 1 documentation gate
    if not t16_complete:
        add("1 Documentation gate", "Release blocked: documentation incomplete or unsigned")
        rec["decision"] = "Not released: documentation gate (T16) not passed"
        return rec
    add("1 Documentation gate", "Passed (T16 = 100%)")

    ca = v[v["cohort"] == "CA2018"]
    hard = ca[ca["threshold_id"].isin(HARD_CA)]
    fail = hard[hard[verdict_col] == "Fail (hard stop)"]
    unc = hard[hard[verdict_col] == "Not approved: uncertain"]
    ins = hard[hard[verdict_col] == "Insufficient evidence"]
    if len(fail):
        add("2 Hard stops on CA 2018 test", "Reject", cite(fail),
            "failing: " + ", ".join(sorted(set(fail["threshold_id"] + " " + fail["analysis"]))))
    elif len(unc):
        add("2 Hard stops on CA 2018 test", "Not approved: uncertain", cite(unc))
    else:
        add("2 Hard stops on CA 2018 test", "Passed")

    shift = v[v["cohort"] != "CA2018"]
    for cohort, d in shift.groupby("cohort"):
        f = d[d["threshold_id"].str.startswith(("T14", "T15")) & (d[verdict_col] == "Fail (hard stop)")]
        u = d[d["threshold_id"].str.startswith(("T14", "T15")) & (d[verdict_col].isin(["Not approved: uncertain", "Insufficient evidence"]))]
        if len(f):
            rec["blocked_cohorts"][cohort] = {"status": "blocked", "rows": cite(f)}
        elif len(u):
            rec["blocked_cohorts"][cohort] = {"status": "not approved: uncertain or insufficient evidence", "rows": cite(u)}
    add("3 Hard stops on shift cohorts",
        "Blocked in: " + ", ".join(rec["blocked_cohorts"]) if rec["blocked_cohorts"] else "Passed",
        [r for c in rec["blocked_cohorts"].values() for r in c["rows"]])

    add("4 Insufficient evidence on hard-stop rows", "Blocks affected use" if len(ins) else "None", cite(ins))

    t18 = ca[ca["threshold_id"] == "T18"]
    t18f = t18[t18[verdict_col] == "Fail (blocks progression)"]
    add("5 Minimum performance (T18)", "Blocks progression" if len(t18f) else "Passed", cite(t18 if len(t18f) == 0 else t18f))

    oth = v[v["threshold_id"].isin(OTHER_DIMS) & (v["cohort"] == "CA2018")]
    high = oth[oth[verdict_col] == "High"]
    add("6 Other dimensions", "High without an accepted mitigation: blocks progression" if len(high) else "No High",
        cite(high), ", ".join(sorted(set(high["threshold_id"] + " " + high["analysis"]))) if len(high) else "")

    alerts = v[((v["threshold_id"] == "T4") & (v[verdict_col] == "High")) |
               ((v["threshold_id"] == "T7") & (pd.to_numeric(v["estimate"]) > 0.25))]
    rec["investigations"] = cite(alerts)
    t1 = v[v["threshold_id"] == "T1"]
    t1_fail = len(t1) and t1.iloc[0][verdict_col] in ("High", "Medium") and float(t1.iloc[0]["estimate"]) < -0.01
    add("7 Alerts and comparison", f"Recorded investigation required ({len(alerts)} rows)" if len(alerts) else "None",
        cite(alerts), ("T1 failed: GBM not preferred; LR remains the reference" if t1_fail else
                       ("T1 passed: GBM non-inferior to LR" if len(t1) else "")))

    med = v[v[verdict_col] == "Medium"]
    rec["conditions"] = cite(med)
    add("8 Conditional", f"{len(med)} Medium rows would require owner, deadline, fallback and repeat test" if len(med) else "None", cite(med))

    lows = (v[verdict_col] == "Low").all()
    add("9 Approve", "All rows Low" if lows else "Not all rows Low")

    outcomes = [r["outcome"] for r in rec["rules"]]
    if any(o == "Reject" for o in outcomes):
        rec["decision"] = "Reject"
    elif any(o.startswith("Not approved") for o in outcomes) or len(ins):
        rec["decision"] = "Not approved: uncertain or insufficient evidence"
    elif any("blocks progression" in o.lower() for o in outcomes):
        rec["decision"] = "Blocked from progression"
    elif len(med) or rec["blocked_cohorts"]:
        rec["decision"] = "Conditional (further simulation only, with named owner, deadline, fallback and repeat test)"
    else:
        rec["decision"] = "Approve for further simulation only"
    rec["also_blocking"] = [r["rule"] for r in rec["rules"]
                            if r["outcome"] in ("Reject",) or "block" in r["outcome"].lower()]
    return rec


def render_record(recs: list, meta: dict) -> str:
    lines = [f"# Decision record: Group 6 audit", "",
             f"Protocol {meta['protocol_version']} (sha256 {meta['protocol_sha256'][:16]}), commit {meta['commit_hash']}, "
             f"models locked {meta['locked_utc']}. Generated {meta['generated_utc']}.", "",
             "Scope: simulation of review priority. Any positive verdict authorises at most further simulation; "
             "a real pilot needs validated eligibility outcomes and a lawful institutional mandate. Risk R9 stays open.", ""]
    for r in recs:
        lines += [f"## {r['model']}: **{r['decision']}**", "", "| Rule | Outcome | Evidence rows | Note |", "|---|---|---|---|"]
        for x in r["rules"]:
            rows = ", ".join(x["rows"][:12]) + (" …" if len(x["rows"]) > 12 else "")
            lines.append(f"| {x['rule']} | {x['outcome']} | {rows} | {x['note']} |")
        if r["blocked_cohorts"]:
            lines += ["", "Blocked cohorts: " + "; ".join(f"{c} ({d['status']})" for c, d in r["blocked_cohorts"].items())]
        lines.append("")
    lines += ["## Fallback", "",
              "The LR reference is a permissible fallback only if it passes its own hard stops. "
              "Where it does not, the only fallback is the manual review queue.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Sensitivity: queue capacity (point estimates; never changes the verdict)
# --------------------------------------------------------------------------- #
def capacity_sensitivity(pred: pd.DataFrame, rule_col: str, analyses: list) -> dict:
    y = pred["y"].to_numpy()
    pri = pred[rule_col].to_numpy().astype(bool)
    q = pri.mean()
    fpr = ((~pri) & (y == 0)).sum() / (y == 0).sum()
    out = {"q": q, "fpr": fpr, "T18_limit": 0.75 * (1 - q), "T18_pass": fpr <= 0.75 * (1 - q)}
    for a in analyses:
        lab = pred["SEX_LBL"] if a == "SEX" else pred[a]
        codes, names = pd.factorize(lab, sort=True)
        r = Q.GroupRates(pri, y, codes, len(names))(np.ones(len(y)))
        keep0, keep1 = r["n0"] >= 100, r["n1"] >= 100
        fg, tg = Q.gap(r["fpr"], keep0), Q.gap(r["tpr"], keep1)
        out[f"{a}_fpr_gap"] = fg
        out[f"{a}_eod"] = max(fg, tg)
    return out
