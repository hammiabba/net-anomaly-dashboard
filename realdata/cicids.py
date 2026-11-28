"""Load CIC-IDS2017 GeneratedLabelledFlows CSVs and aggregate them per minute.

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

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

BENIGN = "BENIGN"

# Where to find the CSVs. CICIDS_PATH is the name to use; CICIDS_DIR is the
# older name and still works as a fallback.
ENV_VAR = "CICIDS_PATH"
FALLBACK_ENV_VAR = "CICIDS_DIR"
CAPTURE_START_HOUR = 8  # hours < 8 on the 12-hour clock are really p.m.

# Columns we need from the raw files, after stripping spaces.
COLUMNS = (
    "Source IP", "Destination IP", "Destination Port", "Timestamp", "Flow Duration",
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

# Minute totals (the original feature set).
FEATURE_COLUMNS = [
    "flow_count", "total_bytes", "total_packets", "unique_src_ips",
    "unique_dst_ports", "mean_flow_duration", "syn_flag_count",
]
# Busiest single source in the minute: for each feature, the max over source
# IPs. One noisy machine stands out here even when minute totals look normal.
SOURCE_FEATURE_COLUMNS = [
    "max_src_flow_count", "max_src_unique_dst_ports", "max_src_unique_dst_ips",
    "max_src_failed_flows",
]
ALL_FEATURE_COLUMNS = FEATURE_COLUMNS + SOURCE_FEATURE_COLUMNS

# A flow counts as failed/short if it carried no payload in either direction
# or had at most this many packets: rejected or unanswered connections, port
# probes, and quick failed logins all look like this.
SHORT_FLOW_MAX_PACKETS = 2

# Byte and packet totals are heavily skewed: most minutes are small and a few
# are huge. Detectors that use the mean/std (or scale features before an
# Isolation Forest) let those few minutes dominate, so we use log1p first.
LOG_SCALED_COLUMNS = ("total_bytes", "total_packets")


def data_dir_from_env(env=None) -> tuple[str, str] | None:
    """``(variable name, folder)`` from ``$CICIDS_PATH``, else ``$CICIDS_DIR``,
    else None. Blank values are ignored."""
    env = os.environ if env is None else env
    for name in (ENV_VAR, FALLBACK_ENV_VAR):
        value = (env.get(name) or "").strip()
        if value:
            return name, value
    return None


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


def is_failed_or_short(bytes_: pd.Series, packets: pd.Series) -> pd.Series:
    """True for flows with no payload at all or very few packets."""
    return (bytes_ == 0) | (packets <= SHORT_FLOW_MAX_PACKETS)


def log_scale(X: pd.DataFrame, columns=LOG_SCALED_COLUMNS) -> pd.DataFrame:
    """Return a copy of ``X`` with ``log1p`` applied to the given columns
    (those that are present). Other columns are unchanged."""
    X = X.copy()
    for col in columns:
        if col in X.columns:
            X[col] = np.log1p(X[col].clip(lower=0))
    return X


def aggregate_minutes(flows: pd.DataFrame) -> pd.DataFrame:
    """One row per minute: traffic features, ``is_attack`` (any non-BENIGN
    flow) and ``attack_type`` (most common non-BENIGN label, or BENIGN).

    Besides minute totals (``FEATURE_COLUMNS``) each row has per-source
    features (``SOURCE_FEATURE_COLUMNS``): group the minute's flows by source
    IP and take the max over sources. Each max is taken separately, so they
    can come from different sources."""
    df = flows.assign(
        minute=flows["Timestamp"].dt.floor("min"),
        bytes=flows["Total Length of Fwd Packets"] + flows["Total Length of Bwd Packets"],
        packets=flows["Total Fwd Packets"] + flows["Total Backward Packets"],
    )
    g = df.groupby("minute")
    out = pd.DataFrame({
        "flow_count": g.size(),
        "total_bytes": g["bytes"].sum(),
        "total_packets": g["packets"].sum(),
        "unique_src_ips": g["Source IP"].nunique(),
        "unique_dst_ports": g["Destination Port"].nunique(),
        "mean_flow_duration": g["Flow Duration"].mean(),
        "syn_flag_count": g["SYN Flag Count"].sum(),
    })

    df["failed"] = is_failed_or_short(df["bytes"], df["packets"])
    per_src = df.groupby(["minute", "Source IP"]).agg(
        max_src_flow_count=("failed", "size"),
        max_src_unique_dst_ports=("Destination Port", "nunique"),
        max_src_unique_dst_ips=("Destination IP", "nunique"),
        max_src_failed_flows=("failed", "sum"),
    )
    out = out.join(per_src.groupby(level="minute").max()).astype(float)

    attacks = df[df["Label"] != BENIGN]
    main_type = (
        attacks.groupby(["minute", "Label"]).size()
        .sort_values(ascending=False).reset_index()
        .drop_duplicates("minute").set_index("minute")["Label"]
    )
    out["attack_type"] = main_type.reindex(out.index).fillna(BENIGN)
    out["is_attack"] = (out["attack_type"] != BENIGN).astype(int)
    out["day"] = out.index.day_name()
    out.index.name = "minute"
    return out
