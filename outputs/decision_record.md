# Decision record: Group 6 audit

Protocol 1.1 (sha256 e7adff778abf359f), commit 8ff9433, models locked 2026-11-28T11:15:42+00:00. Generated 2026-11-28T12:32:04+00:00.

Scope: simulation of review priority. Any positive verdict authorises at most further simulation; a real pilot needs validated eligibility outcomes and a lawful institutional mandate. Risk R9 stays open.

## LR: **Reject**

| Rule | Outcome | Evidence rows | Note |
|---|---|---|---|
| 1 Documentation gate | Passed (T16 = 100%) |  |  |
| 2 Hard stops on CA 2018 test | Reject | A009, A010, A013, A014 | failing: T17 RACE_GRP, T17 SEX_x_RACE, T5 RACE_GRP, T5 SEX_x_RACE |
| 3 Hard stops on shift cohorts | Blocked in: CA2014, CA2022, NY2018, TX2018 | A136, A137, A138, A139, A045, A046, A047, A048, A027, A028, A029, A030 … |  |
| 4 Insufficient evidence on hard-stop rows | None |  |  |
| 5 Minimum performance (T18) | Passed | A002 |  |
| 6 Other dimensions | High without an accepted mitigation: blocks progression | A007, A011 | T3 RACE_GRP, T3 SEX_x_RACE |
| 7 Alerts and comparison | Recorded investigation required (3 rows) | A008, A012, B008 |  |
| 8 Conditional | 1 Medium rows would require owner, deadline, fallback and repeat test | B008 |  |
| 9 Approve | Not all rows Low |  |  |

Blocked cohorts: CA2014 (blocked); CA2022 (blocked); NY2018 (blocked); TX2018 (blocked)

## GBM: **Reject**

| Rule | Outcome | Evidence rows | Note |
|---|---|---|---|
| 1 Documentation gate | Passed (T16 = 100%) |  |  |
| 2 Hard stops on CA 2018 test | Reject | A059, A060, A063, A064 | failing: T17 RACE_GRP, T17 SEX_x_RACE, T5 RACE_GRP, T5 SEX_x_RACE |
| 3 Hard stops on shift cohorts | Blocked in: CA2014, CA2022, NY2018, TX2018 | A186, A187, A188, A189, A095, A096, A097, A098, A075, A076, A077, A078 … |  |
| 4 Insufficient evidence on hard-stop rows | None |  |  |
| 5 Minimum performance (T18) | Passed | A052 |  |
| 6 Other dimensions | High without an accepted mitigation: blocks progression | A057, A061, B016 | T11 overall, T3 RACE_GRP, T3 SEX_x_RACE |
| 7 Alerts and comparison | Recorded investigation required (2 rows) | A058, A062 | T1 passed: GBM non-inferior to LR |
| 8 Conditional | 1 Medium rows would require owner, deadline, fallback and repeat test | B018 |  |
| 9 Approve | Not all rows Low |  |  |

Blocked cohorts: CA2014 (blocked); CA2022 (blocked); NY2018 (blocked); TX2018 (blocked)

## Fallback

The LR reference is a permissible fallback only if it passes its own hard stops. Where it does not, the only fallback is the manual review queue.
