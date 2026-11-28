"""Helpers for showing one CIC-IDS2017 day in the dashboard.

Nothing here imports Streamlit, so it can be tested on its own. The
dashboard (``dashboard/cicids_view.py``) wires these to sidebar widgets.

The setup matches ``python -m realdata.evaluate``: train on Monday (all
benign), predict the chosen day minute by minute. Because each minute is
predicted on its own, a day's numbers are that day's share of the full
Tuesday-Friday evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_fscore_support

from detector.detectors import IsolationForestDetector, ZScoreDetector

from .cicids import BENIGN, ENV_VAR, FALLBACK_ENV_VAR, data_dir_from_env
from .evaluate import FEATURE_SETS, SUSPECT_WINDOW, TRAIN_DAY, select_features

DATASET_URL = "https://www.unb.ca/cic/datasets/ids-2017.html"
TEST_DAYS = ("Tuesday", "Wednesday", "Thursday", "Friday")
DETECTORS = ("Raw Z-score", "Robust Z-score", "Isolation Forest")
SUSPECT_DAY = "Thursday"
SUSPECT_LABEL = "suspect: port scan by 192.168.10.8, labeled BENIGN"

# Back-to-back attack minutes of the same type are drawn as one shaded
# period. Gaps are kept, so the shading shows exactly the labeled minutes
# (merging across gaps would, e.g., make the Thursday afternoon scan window
# look labeled when only 14 of its minutes contain an Infiltration flow).
MERGE_GAP = pd.Timedelta(0)

FEATURE_TITLES = {
    "flow_count": "Flows",
    "total_bytes": "Bytes",
    "total_packets": "Packets",
    "unique_src_ips": "Unique source IPs",
    "unique_dst_ports": "Unique destination ports",
    "mean_flow_duration": "Mean flow duration (us)",
    "syn_flag_count": "SYN flags",
    "max_src_flow_count": "Busiest source: flows",
    "max_src_unique_dst_ports": "Busiest source: destination ports",
    "max_src_unique_dst_ips": "Busiest source: destination IPs",
    "max_src_failed_flows": "Busiest source: failed/short flows",
}

ATTACK_COLORS = [
    "#4c78a8", "#59a14f", "#b07aa1", "#9c755f", "#76b7b2",
    "#edc948", "#bab0ac", "#86bcb6", "#d4a6c8", "#a0cbe8",
]
LABEL_ROW = 16  # px between label rows above the charts
DETECTED_COLOR = "red"
SUSPECT_COLOR = "darkorange"


def resolve_data_dir(override: str | None = None,
                     env: dict | None = None) -> Path | None:
    """The sidebar text box wins; otherwise ``$CICIDS_PATH``, then
    ``$CICIDS_DIR``; otherwise None."""
    if override and str(override).strip():
        return Path(str(override).strip()).expanduser()
    found = data_dir_from_env(env)
    return Path(found[1]).expanduser() if found else None


def missing_data_message() -> str:
    return (
        "**CIC-IDS2017 data not found.**\n\n"
        f"1. Download `GeneratedLabelledFlows.zip` from {DATASET_URL} "
        "(the flow CSVs with source IPs and timestamps).\n"
        "2. Unzip it and find the folder with the eight `*.pcap_ISCX.csv` files.\n"
        f"3. Set `{ENV_VAR}` to that folder before starting the dashboard, "
        "or paste the path in the sidebar box. "
        f"(`{FALLBACK_ENV_VAR}` also works.)\n\n"
        "The first load reads about 2.8 million flows and takes a little while; "
        "after that it is cached."
    )


def build_detector(name: str, contamination: float = 0.05,
                   z_threshold: float = 3.0):
    if name == "Raw Z-score":
        return ZScoreDetector(threshold=z_threshold)
    if name == "Robust Z-score":
        return ZScoreDetector(threshold=z_threshold, robust=True)
    if name == "Isolation Forest":
        return IsolationForestDetector(contamination=contamination)
    raise ValueError(f"unknown detector {name!r}")


def train_detector(minutes: pd.DataFrame, name: str, feature_set: str,
                   contamination: float = 0.05, z_threshold: float = 3.0):
    train = minutes[minutes["day"] == TRAIN_DAY]
    if train.empty:
        raise ValueError("no Monday minutes to train on")
    det = build_detector(name, contamination, z_threshold)
    det.train(select_features(train, feature_set))
    return det


def detect_day(minutes: pd.DataFrame, day: str, detector,
               feature_set: str) -> pd.DataFrame:
    """The chosen day's minutes with a 0/1 ``predicted`` column."""
    if day not in TEST_DAYS:
        raise ValueError(f"day must be one of {TEST_DAYS}")
    rows = minutes[minutes["day"] == day].copy()
    if rows.empty:
        raise ValueError(f"no minutes for {day}")
    rows["predicted"] = detector.predict(select_features(rows, feature_set))
    return rows


def day_metrics(rows: pd.DataFrame) -> dict:
    y, pred = rows["is_attack"].to_numpy(), rows["predicted"].to_numpy()
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    return {
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "false_alarms": int(((pred == 1) & (y == 0)).sum()),
        "flagged": int(pred.sum()),
        "attack_minutes": int(y.sum()),
        "minutes": len(rows),
    }


def recall_by_type(rows: pd.DataFrame) -> pd.DataFrame:
    attacks = rows[rows["attack_type"] != BENIGN]
    if attacks.empty:
        return pd.DataFrame(columns=["attack type", "minutes", "flagged", "recall"])
    g = attacks.groupby("attack_type")["predicted"]
    out = pd.DataFrame({"minutes": g.size(), "flagged": g.sum(), "recall": g.mean()})
    out = out.reset_index().rename(columns={"attack_type": "attack type"})
    return out.sort_values("minutes", ascending=False, ignore_index=True)


def suspect_window(day: str):
    """``(start, end)`` of the suspect window on its day (end exclusive), else None."""
    if day != SUSPECT_DAY:
        return None
    start, end = (pd.Timestamp(t).floor("min") for t in SUSPECT_WINDOW)
    return start, end + pd.Timedelta(minutes=1)


def suspect_false_alarms(rows: pd.DataFrame, day: str) -> int | None:
    win = suspect_window(day)
    if win is None:
        return None
    inside = (rows.index >= win[0]) & (rows.index < win[1])
    return int(((rows["predicted"] == 1) & (rows["is_attack"] == 0) & inside).sum())


def attack_periods(rows: pd.DataFrame, gap: pd.Timedelta = MERGE_GAP) -> list[tuple]:
    """Runs of attack minutes as ``(start, end, attack_type)``, end exclusive.
    A minute joins the previous run if it has the same type and starts at
    most ``gap`` after that run ends (``gap=0``: back-to-back only)."""
    attacks = rows[rows["attack_type"] != BENIGN]["attack_type"].sort_index()
    periods: list[list] = []
    one = pd.Timedelta(minutes=1)
    for ts, kind in attacks.items():
        if periods and periods[-1][2] == kind and ts - periods[-1][1] <= gap:
            periods[-1][1] = ts + one
        else:
            periods.append([ts, ts + one, kind])
    return [tuple(p) for p in periods]


def _band(x0, x1, n_charts: int, **style) -> list[dict]:
    """One full-height rectangle from x0 to x1 on each of the first
    ``n_charts`` subplots. Built as plain dicts and set on the layout in one
    go: Plotly's add_vrect(row="all") is very slow with hundreds of bands."""
    out = []
    for i in range(1, n_charts + 1):
        n = "" if i == 1 else str(i)
        out.append(dict(type="rect", x0=x0, x1=x1, xref=f"x{n}",
                        y0=0, y1=1, yref=f"y{n} domain", **style))
    return out


def _label(fig: go.Figure, x, text: str, level: int, color: str,
           xanchor: str = "left") -> None:
    """Text above the top row of charts, at time ``x``, repeated over both
    columns. ``level`` picks the height (1 = lowest)."""
    for xref in ("x", "x2"):
        fig.add_annotation(x=x, y=1.0, xref=xref, yref="paper", text=text,
                           showarrow=False, xanchor=xanchor, yanchor="bottom",
                           yshift=LABEL_ROW * level,
                           font=dict(size=11, color=color))


def day_figure(rows: pd.DataFrame, feature_set: str, day: str) -> go.Figure:
    """One small chart per feature: the raw per-minute values, detected
    minutes as red markers, true attack periods shaded by type, and on
    Thursday the suspect window outlined."""
    columns = list(FEATURE_SETS[feature_set][0])
    n_rows = int(np.ceil(len(columns) / 2))
    fig = make_subplots(
        rows=n_rows, cols=2, shared_xaxes=True, vertical_spacing=0.035,
        subplot_titles=[FEATURE_TITLES.get(c, c) for c in columns],
    )
    detected = rows[rows["predicted"] == 1]
    for i, col in enumerate(columns):
        r, c = divmod(i, 2)
        r, c = r + 1, c + 1
        fig.add_trace(go.Scatter(
            x=rows.index, y=rows[col], mode="lines", line=dict(width=1, color="#555"),
            name=col, showlegend=False, hovertemplate="%{x|%H:%M}  %{y:,.0f}"),
            row=r, col=c)
        fig.add_trace(go.Scatter(
            x=detected.index, y=detected[col], mode="markers",
            marker=dict(color=DETECTED_COLOR, size=5), name="detected",
            legendgroup="detected", showlegend=(i == 0),
            hovertemplate="detected %{x|%H:%M}"), row=r, col=c)

    shapes: list[dict] = []
    periods = attack_periods(rows)
    kinds = list(dict.fromkeys(k for _, _, k in periods))
    color = {k: ATTACK_COLORS[i % len(ATTACK_COLORS)] for i, k in enumerate(kinds)}
    labeled = set()
    for start, end, kind in periods:
        shapes += _band(start, end, len(columns), fillcolor=color[kind],
                        opacity=0.25, line_width=0, layer="below")
        if kind not in labeled:
            # Label each type once, at its first period. Cycle through
            # three heights so neighbouring labels don't overlap.
            _label(fig, start, kind, 1 + len(labeled) % 3, color[kind])
            labeled.add(kind)
    for kind in kinds:  # legend entries for the shading
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=f"attack: {kind}",
            marker=dict(symbol="square", size=12, color=color[kind], opacity=0.5)))

    win = suspect_window(day)
    if win is not None:
        shapes += _band(win[0], win[1], len(columns), fillcolor="rgba(0,0,0,0)",
                        line=dict(color=SUSPECT_COLOR, width=2, dash="dash"))
        # Right-aligned to the window's end so it stays inside the chart.
        _label(fig, win[1], SUSPECT_LABEL, 4, SUSPECT_COLOR, xanchor="right")
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines", name="suspect window",
            line=dict(color=SUSPECT_COLOR, dash="dash", width=2)))

    fig.update_layout(
        shapes=shapes,
        height=max(420, 190 * n_rows),
        margin=dict(t=40 + LABEL_ROW * 5, l=40, r=20, b=30),
        legend=dict(orientation="h", y=-0.04, yanchor="top"),
        title=dict(text=f"{day}: per-minute features", y=0.995),
    )
    # Fix the time range to the day's data; long labels would otherwise
    # stretch the axis past the end of the capture.
    fig.update_xaxes(tickformat="%H:%M",
                     range=[rows.index.min(), rows.index.max() + pd.Timedelta(minutes=1)])
    if len(columns) % 2:  # right column's bottom cell is empty: label its last chart
        fig.update_xaxes(showticklabels=True, row=n_rows - 1, col=2)
    return fig
