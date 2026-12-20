"""Download, verify, audit, and aggregate UCI Online Retail II into a weekly SKU panel."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from retail_ml.config import DataConfig
from retail_ml.data.schemas import validate_weekly_panel

logger = logging.getLogger(__name__)

# Matches classic non-merchandise test/adjustment prefixes found in Online Retail II.
_NON_PRODUCT_REGEX = re.compile(
    r"^(TEST|ADJUST|GIFT|DCGS|BANK|CRUK|AMAZONFEE|DOT|POST|PADS|M|D|S|B|C2)$"
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_zip(url: str, raw_dir: Path, overwrite: bool = False) -> Path:
    """Download the UCI Online Retail II zip archive atomically if missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "online_retail_ii.zip"
    if zip_path.exists() and not overwrite:
        logger.info("Using cached archive at %s", zip_path)
        return zip_path

    tmp_path = raw_dir / ".online_retail_ii.zip.part"
    logger.info("Downloading %s -> %s", url, zip_path)
    req = urllib.request.Request(url, headers={"User-Agent": "retail-demand-inventory-ml/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(zip_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return zip_path


def extract_workbook(zip_path: Path, raw_dir: Path) -> Path:
    """Extract the xlsx workbook from the downloaded zip archive."""
    xlsx_path = raw_dir / "online_retail_II.xlsx"
    if xlsx_path.exists():
        logger.info("Using cached workbook at %s", xlsx_path)
        return xlsx_path

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [name for name in zf.namelist() if name.lower().endswith(".xlsx")]
        if not members:
            raise FileNotFoundError(f"No .xlsx file found inside {zip_path}")
        member = members[0]
        logger.info("Extracting %s from %s", member, zip_path)
        with zf.open(member) as src, xlsx_path.open("wb") as dst:
            dst.write(src.read())
    return xlsx_path


def _normalize_raw_frame(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Invoice": "invoice",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "price",
        "Customer ID": "customer_id",
        "Country": "country",
    }
    missing = [k for k in rename_map if k not in df.columns]
    if missing:
        raise ValueError(f"Unexpected workbook columns, missing: {missing}")

    out = df[list(rename_map.keys())].rename(columns=rename_map).copy()
    out["invoice"] = out["invoice"].astype(str).str.strip()
    out["stock_code"] = out["stock_code"].astype(str).str.strip().str.upper()
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["invoice_date"] = pd.to_datetime(out["invoice_date"], errors="coerce")
    return out


def is_non_product_code(series: pd.Series, excluded: tuple[str, ...]) -> pd.Series:
    """Flag adjustment, postage, fee, and test StockCodes."""
    excl = set(excluded)
    upper = series.astype(str).str.strip().str.upper()
    return (
        upper.isin(excl)
        | upper.str.match(_NON_PRODUCT_REGEX, na=False)
        | upper.str.startswith("TEST", na=False)
        | upper.str.startswith("GIFT", na=False)
        | upper.str.startswith("DCGS", na=False)
        | upper.str.startswith("ADJUST", na=False)
    )


def build_weekly_panel(
    raw_df: pd.DataFrame,
    excluded_stock_codes: tuple[str, ...],
    drop_incomplete_last_week: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw transactions and aggregate to a dense weekly SKU panel."""
    audit: dict[str, Any] = {}
    audit["raw_rows"] = int(len(raw_df))

    missing_customer_raw = int(raw_df["customer_id"].isna().sum())
    audit["raw_missing_customer_id_rows"] = missing_customer_raw

    valid_ts = raw_df["invoice_date"].dropna()
    audit["raw_min_date"] = valid_ts.min().strftime("%Y-%m-%d %H:%M:%S")
    audit["raw_max_date"] = valid_ts.max().strftime("%Y-%m-%d %H:%M:%S")
    audit["raw_unique_stock_codes"] = int(raw_df["stock_code"].nunique())

    # Exact duplicate rows audit (kept separate from cancellations).
    dup_rows = int(raw_df.duplicated().sum())
    audit["exact_duplicate_rows_dropped"] = dup_rows
    df = raw_df.drop_duplicates().copy()

    # Track cancellations and invalid rows independently before filtering.
    is_cancelled = df["invoice"].str.upper().str.startswith("C", na=False)
    is_non_pos_qty = df["quantity"].isna() | (df["quantity"] <= 0)
    is_non_pos_price = df["price"].isna() | (df["price"] <= 0)
    is_non_prod = is_non_product_code(df["stock_code"], excluded_stock_codes)
    is_bad_date = df["invoice_date"].isna()

    audit["cancelled_invoice_rows"] = int(is_cancelled.sum())
    audit["non_positive_quantity_rows"] = int(is_non_pos_qty.sum())
    audit["non_positive_price_rows"] = int(is_non_pos_price.sum())
    audit["non_product_stock_code_rows"] = int(is_non_prod.sum())
    audit["invalid_date_rows"] = int(is_bad_date.sum())

    top_excluded = df.loc[is_non_prod, "stock_code"].value_counts().head(20).to_dict()
    audit["top_excluded_stock_codes"] = {str(k): int(v) for k, v in top_excluded.items()}

    keep_mask = ~(is_cancelled | is_non_pos_qty | is_non_pos_price | is_non_prod | is_bad_date)
    clean = df.loc[keep_mask].copy()
    audit["clean_rows"] = int(len(clean))
    audit["clean_missing_customer_id_rows"] = int(clean["customer_id"].isna().sum())
    audit["clean_unique_stock_codes"] = int(clean["stock_code"].nunique())
    audit["clean_total_units"] = float(clean["quantity"].sum())

    # Monday-aligned week_start (day_of_week: Monday=0 .. Sunday=6).
    dates = clean["invoice_date"].dt.normalize()
    clean["week_start"] = dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
    clean["revenue"] = clean["quantity"] * clean["price"]

    raw_max_date = clean["invoice_date"].max().normalize()
    last_week_start = raw_max_date - pd.to_timedelta(raw_max_date.day_of_week, unit="D")
    last_week_end_expected = last_week_start + pd.Timedelta(days=6)
    last_week_is_partial = bool(raw_max_date < last_week_end_expected)

    audit["last_week_start"] = last_week_start.strftime("%Y-%m-%d")
    audit["last_week_max_transaction_date"] = raw_max_date.strftime("%Y-%m-%d")
    audit["last_week_is_partial"] = last_week_is_partial
    audit["last_week_dropped"] = False

    if drop_incomplete_last_week and last_week_is_partial:
        dropped_rows = int((clean["week_start"] == last_week_start).sum())
        clean = clean.loc[clean["week_start"] < last_week_start].copy()
        audit["last_week_dropped"] = True
        audit["last_week_dropped_rows"] = dropped_rows

    # Aggregate observed (stock_code, week_start) activity.
    weekly_obs = clean.groupby(["stock_code", "week_start"], as_index=False).agg(
        quantity=("quantity", "sum"),
        revenue=("revenue", "sum"),
        n_invoices=("invoice", "nunique"),
        n_customers=("customer_id", "nunique"),
    )
    weekly_obs["avg_unit_price"] = np.where(
        weekly_obs["quantity"] > 0,
        weekly_obs["revenue"] / weekly_obs["quantity"],
        0.0,
    )

    # Record panel span and validate sparse-to-dense zero-fill bounds.
    min_week = weekly_obs["week_start"].min()
    max_week = weekly_obs["week_start"].max()
    all_weeks = pd.date_range(min_week, max_week, freq="W-MON")

    audit["panel_min_week"] = min_week.strftime("%Y-%m-%d")
    audit["panel_max_week"] = max_week.strftime("%Y-%m-%d")
    audit["panel_num_weeks"] = int(len(all_weeks))
    audit["panel_observed_sku_weeks"] = int(len(weekly_obs))

    # Keep only observed SKU-weeks in the global panel file; cohort selection
    # densifies the selected SKU universe strictly inside each window to avoid
    # unnecessary memory bloat and preserve zero-demand weeks for modeled SKUs.
    validated = validate_weekly_panel(weekly_obs)
    return validated, audit


def fetch_and_prepare(
    cfg: DataConfig, overwrite: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full download, checksum, parsing, audit, and parquet export."""
    zip_path = download_zip(cfg.url, cfg.raw_dir, overwrite=overwrite)
    zip_sha = sha256_file(zip_path)
    xlsx_path = extract_workbook(zip_path, cfg.raw_dir)
    xlsx_sha = sha256_file(xlsx_path)

    logger.info("Reading workbook sheets from %s", xlsx_path)
    sheets = pd.read_excel(xlsx_path, sheet_name=None, engine="openpyxl")
    frames = []
    sheet_counts: dict[str, int] = {}
    for sheet_name, df in sheets.items():
        sheet_counts[str(sheet_name)] = int(len(df))
        frames.append(_normalize_raw_frame(df))
    raw_df = pd.concat(frames, ignore_index=True)

    weekly_df, audit = build_weekly_panel(
        raw_df,
        excluded_stock_codes=cfg.excluded_stock_codes,
        drop_incomplete_last_week=cfg.drop_incomplete_last_week,
    )
    audit["zip_sha256"] = zip_sha
    audit["xlsx_sha256"] = xlsx_sha
    audit["sheet_row_counts"] = sheet_counts
    audit["source_url"] = cfg.url

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    weekly_df.to_parquet(cfg.weekly_panel_path, index=False)
    with cfg.audit_path.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, sort_keys=True)
    logger.info("Saved weekly panel (%d rows) to %s", len(weekly_df), cfg.weekly_panel_path)
    logger.info("Saved data audit to %s", cfg.audit_path)
    return weekly_df, audit
