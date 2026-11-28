# Group 6 · Responsible AI audit (Ethical AI final project)

Lawal Adeolu Ridhwan and Prithu Proshan Sharma · AI Major Master's Program, Woosong University

A technical audit of a **simulated review-priority model** on Folktables ACSIncome (US Census ACS PUMS).
Two models are audited, logistic regression (LR, reference) and LightGBM (GBM, candidate), across eight dimensions:
performance, calibration, fairness, explainability, robustness, reliability, privacy and distribution shift.
The label is personal income above USD 50,000, a proxy for need, so every result describes a simulation, not real
benefit eligibility.

## Decision: Reject for both models

Both LR and GBM fail the primary-harm hard stop: people at or below the income cutoff are wrongly moved down the
review queue far more often in some race and sex × race groups than in others. Accuracy and calibration pass, and the
failure holds in all four shift cohorts. The only permissible fallback is the manual review queue.

![Scorecard at a glance](outputs/figures/fig9_scorecard_overview.png)

- Decision record: [outputs/decision_record.md](outputs/decision_record.md)
- Full scorecard, 224 atomic rows: [outputs/scorecard_full.csv](outputs/scorecard_full.csv)

## Key figures

![Primary harm by sex × race](outputs/figures/fig1_primary_harm_sex_x_race.png)

![FPR gap by race in every cohort](outputs/figures/fig2_fpr_gap_race_by_cohort.png)

![AUROC by cohort](outputs/figures/fig3_auroc_by_cohort.png)

All nine figures are in [outputs/figures](outputs/figures).

## Integrity of the audit

| Commit | What it records |
|---|---|
| `8ff9433` | Frozen protocol v1.1 (`config/protocol.yaml`), committed before any model was fitted, the threshold was selected or any test cohort was scored |
| `5bbef5e` | Locked models, both scorecards, signed documentation and the decision record |

## Reproduce

Run the notebooks in `notebooks/` in order on Google Colab (Runtime → Run all), with this repository's `src/`,
`config/`, `outputs/` and `splits/` folders in `MyDrive/group6-audit/`.

1. `Group6_Step1_Provenance.ipynb`: download the five cohorts, verify checksums, lock the household split
2. `Group6_Step2_Freeze.ipynb`: build both feature specifications, freeze the protocol
3. `Group6_Step3_Develop_Lock_Score.ipynb`: tune, calibrate, lock the cutoff, score every cohort once
4. `Group6_Step4_Scorecard_A.ipynb`: performance, calibration, fairness, primary harm and shift rows
5. `Group6_Step5_Modules.ipynb`: robustness, reliability, explainability, privacy and shift detection
6. `Group6_Step6_Decision.ipynb`: documentation gate, full scorecard, decision record, sensitivity analyses
7. `Group6_Step7_Figures.ipynb`: the report figures (reads saved results only)

The Census files are not stored here; Step 1 downloads them and checks them against the recorded checksums.
Reruns on different hardware reproduced every verdict; individual estimates differed by at most 0.0003.

The pipeline code was written with AI assistance and verified by the authors; see the report's AI-use statement.
