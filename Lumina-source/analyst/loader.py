"""Turn raw uploaded bytes into a clean, typed pandas DataFrame."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_ROWS = 250_000

MONEY_HINTS = (
    "revenue", "sales", "amount", "price", "cost", "profit", "spend", "salary",
    "budget", "gmv", "mrr", "arr", "income", "margin", "value", "fee", "turnover",
)
DATE_HINTS = ("date", "day", "month", "year", "time", "timestamp", "period", "created", "updated", "dt")


@dataclass
class LoadedData:
    frame: pd.DataFrame
    notes: list[str]


def _sniff_sep(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except Exception:
        return ","


def _read_csv(raw: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        sep = _sniff_sep(text[:16384])
        for engine in ("python", "c"):
            try:
                return pd.read_csv(
                    io.StringIO(text),
                    sep=sep,
                    engine=engine,
                    on_bad_lines="skip",
                    skip_blank_lines=True,
                )
            except Exception as exc:  # pragma: no cover - fallback path
                last_error = exc
    raise ValueError(f"Could not read this CSV file ({last_error}).")


def _read_excel(raw: bytes, filename: str) -> pd.DataFrame:
    suffix = filename.rsplit(".", 1)[-1].lower()
    if suffix == "xls":
        raise ValueError("Legacy .xls files aren't supported — re-save as .xlsx or CSV.")
    return pd.read_excel(io.BytesIO(raw), engine="openpyxl", sheet_name=0)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    seen: set[str] = set()
    columns: list[str] = []
    for index, column in enumerate(df.columns):
        name = str(column).strip()
        if not name or name.lower().startswith("unnamed"):
            name = f"Column {index + 1}"
        base, suffix = name, 2
        while name in seen:
            name = f"{base} ({suffix})"
            suffix += 1
        seen.add(name)
        columns.append(name)
    df.columns = columns
    return df


def _coerce_numeric(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series
    text = series.astype("string").str.strip()
    cleaned = text.str.replace(r"[$\u20ac\u00a3\u20b9,%\s]", "", regex=True)
    cleaned = cleaned.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    converted = pd.to_numeric(cleaned, errors="coerce")
    known = text.notna() & (text != "")
    if not known.any():
        return series
    ratio = float((converted.notna() & known).sum()) / float(known.sum())
    is_money = any(hint in name.lower() for hint in MONEY_HINTS)
    if ratio >= (0.5 if is_money else 0.92):
        return converted
    return series


def _coerce_datetime(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return series
    text = series.astype("string").str.strip()
    sample = text.dropna().head(500)
    if sample.empty:
        return series
    looks_like_date = any(hint in name.lower() for hint in DATE_HINTS)
    try:
        probe = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        return series
    hit_rate = float(probe.notna().mean())
    if hit_rate < (0.6 if looks_like_date else 0.97):
        return series
    try:
        full = pd.to_datetime(text, errors="coerce", format="mixed")
    except Exception:
        return series
    if float(full.notna().mean()) < 0.6:
        return series
    return full


def load_dataframe(raw: bytes, filename: str) -> LoadedData:
    """Read a CSV/XLSX upload into a typed DataFrame and tidy it up."""
    if not raw:
        raise ValueError("The uploaded file is empty.")

    suffix = filename.rsplit(".", 1)[-1].lower()
    if suffix in ("csv", "txt", "tsv"):
        df = _read_csv(raw)
    elif suffix in ("xlsx", "xlsm", "xls", "ods"):
        df = _read_excel(raw, filename)
    else:
        raise ValueError("Unsupported file type. Upload a .csv, .tsv or .xlsx file.")

    notes: list[str] = []
    if df.empty:
        raise ValueError("No rows were found in this file.")

    df = _normalize_columns(df)
    df = df.dropna(axis=1, how="all")
    df = df.dropna(axis=0, how="all")

    if len(df) > MAX_ROWS:
        df = df.head(MAX_ROWS).copy()
        notes.append(f"Only the first {MAX_ROWS:,} rows were analysed.")

    for column in list(df.columns):
        df[column] = _coerce_datetime(df[column], column)
        df[column] = _coerce_numeric(df[column], column)

    for column in df.columns:
        if pd.api.types.is_float_dtype(df[column]):
            non_null = df[column].dropna()
            if not non_null.empty and bool((non_null % 1 == 0).all()) and float(non_null.abs().max()) < 1e15:
                df[column] = df[column].astype("Float64").astype("Int64")

    # Drop columns that are a single constant value and not useful as a dimension.
    for column in list(df.columns):
        if df[column].nunique(dropna=True) <= 1:
            notes.append(f"Column “{column}” was dropped because it has only one distinct value.")
            df = df.drop(columns=[column])

    return LoadedData(frame=df.reset_index(drop=True), notes=notes)


def jsonable(value):
    """Convert numpy/pandas scalars so FastAPI can serialise them."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if value is pd.NaT:
        return None
    return value


def clean_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()
