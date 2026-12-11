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
- Supplementary (post hoc) results: [outputs/step8](outputs/step8) and, for the analyses requested in the final-report feedback, [outputs/step9](outputs/step9)

## Key figures

![Primary harm by sex × race](outputs/figures/fig1_v3_primary_harm_sex_x_race.png)

![FPR gap by race in every cohort](outputs/figures/fig2_v3_fpr_gap_race_by_cohort.png)

![AUROC by cohort](outputs/figures/fig3_v3_auroc_by_cohort_matched.png)

All figures are in [outputs/figures](outputs/figures). The `_v2` files and `fig10_local_shap.png` come from the
Step 8 notebook and are the versions used in the final report; `fig11_mitigation.png` (Figure 5.10) comes from Step 9.
Step 10 redraws nine figures for the final layout, at the printed width with no text below 8 pt and no symbols as
footnote markers: `fig2_1_system_architecture.png` (Figure 2.1), the `_v3` files (Figures 5.1, 5.3, 5.4, 5.5, 5.6, 5.7
and 5.8) and `fig8_1_traaf_gates.png` (Figure 8.1); no number changes.

## Integrity of the audit

| Commit | What it records |
|---|---|
| `8ff9433` | Frozen protocol v1.1 (`config/protocol.yaml`), committed before any model was fitted, the threshold was selected or any test cohort was scored |
| `5bbef5e` | Locked models, both scorecards, signed documentation and the decision record |
| `9906a82` | Step 8 supplementary outputs (post hoc; no frozen threshold or verdict changed) |
| `cddb71c` | Step 8 notebook and updated Step 7 notebook |
| `e9baccb` | Report figures from Steps 7 and 8 |
| `3b2577b`, `72439c4`, `f6da470` | Step 9 notebook, outputs and Figure 5.10: fairness mitigation, local SHAP sample, retraining by group, further privacy attacks, inflation-adjusted label (post hoc; no frozen threshold or verdict changed) |
| `9f36c39`, `0214a5a`, `aab7f98`, `e28aafb` | Step 10 notebook and nine redrawn report figures (reads saved results only; no number changed) |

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
8. `Group6_Step8_Supplementary.ipynb`: supplementary, post hoc analyses and the `_v2` report figures (reads the
   locked models and saved results; changes no frozen threshold or verdict)
9. `Group6_Step9_Feedback_Analyses.ipynb`: the analyses requested in the final-report feedback (mitigation comparison,
   local explanation stability on a stratified sample, retraining instability by group, further membership attacks,
   inflation-adjusted label); post hoc, changes no frozen threshold or verdict
10. `Group6_Step10_Final_Figures.ipynb`: final layout of Figures 2.1, 5.1, 5.3 to 5.8 and 8.1 (reads saved results only)

The Census files are not stored here; Step 1 downloads them and checks them against the recorded checksums.
Reruns on different hardware reproduced every verdict; individual estimates differed by at most 0.0003.
Steps 7, 8 and 9 were last run in Google Colab on 9 December 2026.

The pipeline code was written with AI assistance and verified by the authors; see the report's AI-use statement.
