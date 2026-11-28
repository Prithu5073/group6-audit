# Datasheet

**motivation**: Folktables (Ding et al., 2021) derives prediction tasks from ACS PUMS to replace UCI Adult; used here to audit a simulated benefits-triage model.

**composition**: CA2018: 195,665 persons, 111,426 households, 41.1% above USD 50,000; TX2018: 135,924 persons, 83,087 households, 36.5% above USD 50,000; NY2018: 103,021 persons, 60,916 households, 41.5% above USD 50,000; CA2014: 183,941 persons, 107,574 households, 35.5% above USD 50,000; CA2022: 200,577 persons, 114,524 households, 47.3% above USD 50,000

**collection**: U.S. Census Bureau American Community Survey 1-year Public Use Microdata Sample (person files), downloaded by folktables 0.0.12.

**preprocessing**: ACSIncome filter (AGEP > 16, PINCP > 100, WKHP > 0, PWGTP >= 1); RELSHIPP -> RELP crosswalk for 2022; occupation major groups for the common-feature specification; household split by SERIALNO; vocabularies fitted on the training split.

**uses**: Audit research only; not for decisions about individuals; no re-identification attempted.

**distribution**: Public Census files, not redistributed; retrieved from census.gov and verified by SHA-256 checksum.

**maintenance**: Versioned in the private GitHub repository (Amendment 1 commit 8ff9433); re-audit on any change of data or code.

