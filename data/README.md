# Data Source and Hygiene

## Source Attribution

This project uses the **Online Retail II** dataset from the UCI Machine Learning Repository.

- Citation: Daqing Chen, Sai Laing Sain, and Kun Guo (2012), *Data mining for the online retail industry. A case study of RFM model-based customer segmentation using data mining*, Journal of Database Marketing and Customer Strategy Management, 19(3), 197-208.
- UCI Archive URL: `https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip`
- License: **CC BY 4.0** (code in this repository is MIT; raw dataset files are never redistributed here).

## Verified Checksums

- `online_retail_ii.zip` SHA-256: `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`
- `online_retail_II.xlsx` SHA-256: `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`

## Workbook Sheets

| Sheet | Raw rows |
| --- | ---: |
| `Year 2009-2010` | 525,461 |
| `Year 2010-2011` | 541,910 |
| **Total** | **1,067,371** |

Raw transaction timestamps span `2009-12-01 07:45:00` through `2011-12-09 12:50:00` across 5,131 unique `StockCode` values.

## Cleaning and Audit Summary

Run `uv run retail-ml fetch` (or download manually to `data/raw/online_retail_ii.zip` via `curl -fsSL -o data/raw/online_retail_ii.zip https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip` if Python uses a separate CA bundle on your network).

| Audit step | Row count | Notes |
| --- | ---: | --- |
| Raw rows across both sheets | 1,067,371 | Combined `Year 2009-2010` and `Year 2010-2011` |
| Exact duplicate rows dropped | 34,335 | Identical across all 8 columns |
| Cancelled invoices (`Invoice` starts with `C`) | 19,104 | Excluded from gross demand |
| Non-positive quantity (`<= 0` or null) | 22,496 | Overlaps cancellations |
| Non-positive unit price (`<= 0` or null) | 6,019 | Zero-price adjustments and bad debt (overlaps other filters) |
| Non-product `StockCode` values | 5,979 | `POST`, `DOT`, `M`, `C2`, `D`, `S`, `BANK CHARGES`, `ADJUST*`, `AMAZONFEE`, `DCGS*`, `GIFT*`, `PADS`, `CRUK`, `TEST*` (overlaps other filters) |
| Invalid invoice dates | 0 | None present |
| Total removed by overlapping filters (post-dedup) | 29,822 | Union of the 4 filter masks on 1,033,036 deduplicated rows (individual counts sum to 53,598 due to overlap) |
| Clean transaction rows retained | 1,003,214 | 4,707 unique SKUs, 11,187,774 units |
| Missing `Customer ID` in clean rows | 226,637 | **Retained** because guest orders consume physical inventory (`n_customers` counts identified customers only) |
| Partial final week `2011-12-05` dropped | 17,225 | Ends Friday `2011-12-09` (5 of 7 days) |

Note on the first week `2009-11-30`: transactions begin Tuesday `2009-12-01` (6 of 7 calendar days), totaling 144,919 units, which is slightly higher than the following full weeks (`2009-12-07` had 116,246 units and `2009-12-14` had 136,238 units). It is retained in the panel.

## Weekly Calendar Alignment

Timestamps are normalized to Monday-aligned `week_start` buckets. The cleaned panel spans `2009-11-30` to `2011-11-28`, covering **105 calendar weeks** (103 observed weeks with transactions, plus 2 Christmas shutdown weeks `2009-12-28` and `2010-12-27` with zero recorded orders). During modeling, `build_dense_panel` zero-fills missing `(stock_code, week_start)` cells across all 105 calendar weeks so lags and rolling windows never jump over closed weeks.

## Local Storage Policy

`data/raw/*` and `data/processed/*` are gitignored. Automated tests and CI use the small deterministic synthetic panel at `tests/fixtures/synthetic_weekly.csv` (12 synthetic SKUs, 60 weeks).
