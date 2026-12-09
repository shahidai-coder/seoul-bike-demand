# Data

**File:** `SeoulBikeData.csv` — 8,760 hourly rows × 14 columns, 1 Dec 2017 – 30 Nov 2018, no missing values.

**Source:** UCI Machine Learning Repository, dataset 560 — https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand

**Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0).

**Citation:**
> Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R

Introductory paper: Sathishkumar V E, Jangwoo Park, Yongyun Cho (2020). *Using data mining techniques for bike sharing demand prediction in metropolitan city.* Computer Communications, 153, 353–366.

**Notes on the raw file**
- Encoded in Latin-1: the header contains a `°` stored as byte `0xB0`, which is invalid UTF-8. Read with `encoding="latin-1"`.
- Dates are day-first (`dd/mm/yyyy`).
- UCI's metadata (and `ucimlrepo`) lists `Functioning Day` as the target; the actual target is `Rented Bike Count`.

**Sanity check** (values this project's code reproduces): mean `Rented Bike Count` = 704.6, max = 3,556, 295 rows with `Functioning Day = No`.
