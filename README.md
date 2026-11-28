# Group 6 · Responsible AI audit (Ethical AI final project)

Lawal Adeolu Ridhwan and Prithu Proshan Sharma · Woosong University

Technical audit of a simulated review-priority model on Folktables ACSIncome (US Census ACS PUMS).
The frozen protocol is `config/protocol.yaml` (v1.1 = design frozen 13 Nov 2026 + Amendment 1).
Its SHA-256 is recorded in `config/protocol_freeze.json`.

## Reproduce
Run the notebooks in `notebooks/` in order on Google Colab (Runtime → Run all), with this repository's
`src/`, `config/`, `outputs/` and `splits/` folders in `MyDrive/group6-audit/`.

1. `Group6_Step1_Provenance.ipynb`: download the five cohorts, verify checksums, lock the household split
2. `Group6_Step2_Freeze.ipynb`: build both feature specifications, freeze the protocol
3. `Group6_Step3_Develop_Lock_Score.ipynb`: tune, calibrate, lock the cutoff, score every cohort once

The Census files are not stored here; Step 1 downloads them and checks them against the recorded checksums.
