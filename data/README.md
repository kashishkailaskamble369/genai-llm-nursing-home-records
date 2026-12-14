# Data (not included)

The input is the public **CMS Health Deficiencies** dataset (Nursing Home Compare, dataset ID `r5ix-sfxw`), published by the U.S. Centers for Medicare & Medicaid Services. At 165 MB, it's too large to store here.

**Download:** search "Health Deficiencies" on [data.cms.gov/provider-data](https://data.cms.gov/provider-data/), download the CSV, and save it in this folder as:

```
data/project_originaldata.csv
```

| Item | Value |
|---|---|
| Snapshot used | Downloaded October 26, 2026 |
| Rows | 418,947 deficiency citations |
| Facilities | 14,628 nursing homes |
| SHA-256 of our copy | `445e3305b988e7c1e0c0cb21e0e9743a0fd6fff5246a2394f74e2831d69d43e5` |

CMS updates this file regularly, so a newer download will have different rows and a different fingerprint. The notebooks check the row count and the fingerprint and tell you if your copy differs.

**Columns used:** CMS Certification Number (CCN), Provider Name, State, Survey Date, Deficiency Category, Deficiency Tag Number, Scope Severity Code, Deficiency Corrected, Correction Date.
