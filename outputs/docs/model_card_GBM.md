# Model Card Gbm

**intended use**: Simulation of review priority for a means-tested benefit: people with predicted personal income above USD 50,000 move down a review queue (capacity 50%). Research and audit use only.

**out of scope uses**: Any real eligibility, benefit or enforcement decision; any decision without human review; use outside the audited cohorts; use as evidence of a person's need (income is a proxy, risk R9).

**training data**: Folktables ACSIncome, California 2018 ACS PUMS, training split (60% of households, 117,320 persons); eight features, SEX and race excluded from training.

**evaluation data**: California 2018 test split (39,100 persons); shift cohorts TX 2018, NY 2018, CA 2014 (common-feature specification) and CA 2022.

**metrics by group**: AUROC 0.904; ECE 0.009; overall false deprioritisation 0.245; false deprioritisation per 1,000 people at or below the cutoff ranges from 123 (Female × Other single) to 298 (Male × Asian). Full per-group results: outputs/group_metrics.csv.

**limitations**: Label is income, not eligibility; filters exclude non-workers; unweighted sample, not population estimates; loss-threshold privacy attack only; GBM tuning chose the edge of the frozen grid.

**ethical considerations**: Fails the primary-harm fairness hard stop by race and by sex x race; protected attributes are recoverable from the features (proxy AUROC: sex 0.830, race 0.804).

**owner**: Model Owner role in the simulated agency; prepared by Lawal Adeolu Ridhwan and Prithu Proshan Sharma.

**settings**: params {'num_leaves': 31, 'learning_rate': 0.05, 'n_estimators': 300, 'min_child_samples': 100}; Platt a=0.9908, b=0.0388; c*=0.680033

