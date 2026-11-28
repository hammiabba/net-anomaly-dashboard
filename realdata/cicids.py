"""Load CIC-IDS2017 GeneratedLabelledFlows CSVs.

The raw files have several known quirks, all handled here:

- Column names have leading spaces (``" Source IP"``) -> stripped.
- Timestamps are day-first (``7/7/2017 3:30`` is 7 July) and use a 12-hour
  clock *without* AM/PM, some with seconds and some without. Capture ran
  roughly 08:00-17:00, so any hour below 8 is an afternoon hour and gets +12.
- ``Flow Bytes/s`` and ``Flow Packets/s`` contain ``Infinity`` and NaN
  -> both become NaN.
- The Thursday web-attack labels contain a non-UTF-8 byte (0x96, a cp1252
  dash): ``"Web Attack \\x96 Brute Force"`` -> ``"Web Attack - Brute Force"``.
- The Thursday web-attack file ends with ~288k completely empty rows -> dropped.

The data itself is never copied into the repo; pass the folder that holds it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

BENIGN = "BENIGN"
CAPTURE_START_HOUR = 8  # hours < 8 on the 12-hour clock are really p.m.

# Columns we need from the raw files, after stripping spaces.
COLUMNS = (
    "Source IP", "Destination Port", "Timestamp", "Flow Duration",
    "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Flow Bytes/s", "Flow Packets/s", "SYN Flag Count", "Label",
)
RATE_COLUMNS = ("Flow Bytes/s", "Flow Packets/s")
NUMERIC_COLUMNS = (
    "Destination Port", "Flow Duration", "Total Fwd Packets",
    "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "SYN Flag Count",
)


def clean_label(label: str) -> str:
    """Replace non-ASCII junk with '-' and tidy spaces."""
    label = re.sub(r"[^\x20-\x7e]+", "-", str(label))
    return re.sub(r"\s+", " ", label).strip()


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """Parse day-first 12-hour timestamps (with or without seconds) and move
    afternoon hours (1-7 on the clock) to 13-19."""
    raw = raw.astype(str).str.strip()
    ts = pd.to_datetime(raw, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    missing = ts.isna()
    ts[missing] = pd.to_datetime(raw[missing], format="%d/%m/%Y %H:%M",
                                 errors="coerce")
    pm = ts.dt.hour < CAPTURE_START_HOUR
    ts[pm] = ts[pm] + pd.Timedelta(hours=12)
    return ts


def load_file(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read one CSV, clean it, and return ``(flows, summary)``."""
    path = Path(path)
    # latin-1 maps every byte to a character, so the bad label byte can't crash
    # the read; clean_label then normalizes it.
    df = pd.read_csv(
        path, encoding="latin-1", low_memory=False,
        usecols=lambda c: c.strip() in COLUMNS,
    )
    df.columns = df.columns.str.strip()
    missing_cols = set(COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"{path.name}: missing columns {sorted(missing_cols)}")

    n_raw = len(df)
    df = df.dropna(how="all")
    df = df[df["Label"].notna() & df["Timestamp"].notna()].copy()
    n_empty = n_raw - len(df)

    df["Label"] = df["Label"].map(clean_label)
    df["Timestamp"] = parse_timestamps(df["Timestamp"])
    n_bad_ts = int(df["Timestamp"].isna().sum())
    df = df[df["Timestamp"].notna()]

    n_inf = 0
    for col in RATE_COLUMNS:
        vals = pd.to_numeric(df[col], errors="coerce")  # "Infinity" strings too
        n_inf += int(np.isinf(vals).sum())
        df[col] = vals.replace([np.inf, -np.inf], np.nan)
    n_rate_nan = int(df[list(RATE_COLUMNS)].isna().any(axis=1).sum())
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    summary = {
        "file": path.name,
        "rows": len(df),
        "dropped_empty": n_empty,
        "dropped_bad_timestamp": n_bad_ts,
        "infinite_rates": n_inf,
        "rows_with_nan_rate": n_rate_nan,
        "start": df["Timestamp"].min(),
        "end": df["Timestamp"].max(),
        "labels": df["Label"].value_counts().to_dict(),
    }
    return df.reset_index(drop=True), summary


def format_summary(s: dict) -> str:
    labels = ", ".join(f"{k}={v:,}" for k, v in s["labels"].items())
    return (
        f"{s['file']}\n"
        f"  rows={s['rows']:,}  dropped_empty={s['dropped_empty']:,}  "
        f"bad_timestamps={s['dropped_bad_timestamp']:,}  "
        f"inf_values={s['infinite_rates']:,}  nan_rate_rows={s['rows_with_nan_rate']:,}\n"
        f"  time {s['start']:%a %Y-%m-%d %H:%M} -> {s['end']:%H:%M}\n"
        f"  labels: {labels}"
    )


def load_all(data_dir: str | Path, verbose: bool = True) -> pd.DataFrame:
    """Load and concatenate every CSV in ``data_dir``."""
    files = sorted(Path(data_dir).expanduser().glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {data_dir}")
    frames = []
    for f in files:
        df, summary = load_file(f)
        if verbose:
            print(format_summary(summary))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

