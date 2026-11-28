"""CIC-IDS2017 mode of the dashboard.

Shown when "Data source" is set to CIC-IDS2017. The data folder comes from the
sidebar text box, else ``$CICIDS_PATH`` (or the older ``$CICIDS_DIR``). The
minute table and trained detectors are cached, so switching day, detector or
feature set is fast after the first load.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from realdata import view
from realdata.cicids import (
    ENV_VAR, FALLBACK_ENV_VAR, aggregate_minutes, data_dir_from_env, load_all,
)
from realdata.evaluate import FEATURE_SETS, TRAIN_DAY


@st.cache_data(show_spinner="Loading CIC-IDS2017 flows (first time only)...")
def _load_minutes(data_dir: str) -> pd.DataFrame:
    return aggregate_minutes(load_all(data_dir, verbose=False))


@st.cache_resource(show_spinner="Training on Monday...")
def _detector(data_dir: str, name: str, feature_set: str, contamination: float,
              _minutes: pd.DataFrame):
    # data_dir is part of the cache key so a different folder retrains.
    return view.train_detector(_minutes, name, feature_set, contamination)


def _sidebar():
    with st.sidebar:
        st.header("Data")
        from_env = data_dir_from_env()  # (variable name, folder) or None
        override = st.text_input(
            "CIC-IDS2017 folder",
            value="",
            placeholder=from_env[1] if from_env else "folder with the *.pcap_ISCX.csv files",
            help=f"Leave empty to use ${ENV_VAR} (or ${FALLBACK_ENV_VAR}).",
        )
        data_dir = view.resolve_data_dir(override)
        if from_env and not override.strip():
            st.caption(f"Using ${from_env[0]}")

        st.header("Detection")
        day = st.selectbox("Day", view.TEST_DAYS, index=2)
        detector = st.selectbox("Detector", view.DETECTORS, index=1)
        contamination = 0.05
        if detector == "Isolation Forest":
            contamination = st.slider("IF contamination", 0.01, 0.20, 0.05, step=0.01)
        feature_set = st.radio(
            "Feature set", list(FEATURE_SETS), index=1, horizontal=True,
            help="old: minute totals. new: minute totals plus the busiest "
                 "source per minute, with bytes/packets log-scaled.",
        )
    return data_dir, day, detector, contamination, feature_set


def render() -> None:
    data_dir, day, detector_name, contamination, feature_set = _sidebar()

    if data_dir is None:
        st.info(view.missing_data_message())
        return
    if not data_dir.is_dir() or not any(Path(data_dir).glob("*.csv")):
        st.error(f"No CSV files found in `{data_dir}`.")
        st.info(view.missing_data_message())
        return

    try:
        minutes = _load_minutes(str(data_dir))
        det = _detector(str(data_dir), detector_name, feature_set,
                        contamination, minutes)
        rows = view.detect_day(minutes, day, det, feature_set)
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Could not load CIC-IDS2017 from `{data_dir}`: {exc}")
        return

    md = view.day_metrics(rows)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{md['precision']:.3f}")
    c2.metric("Recall", f"{md['recall']:.3f}")
    c3.metric("F1", f"{md['f1']:.3f}")
    c4.metric("False alarms", f"{md['false_alarms']:,}")
    n_train = int((minutes["day"] == TRAIN_DAY).sum())
    st.caption(
        f"Trained on {TRAIN_DAY} ({n_train} minutes, all benign). {day}: "
        f"{md['minutes']} minutes, {md['attack_minutes']} with an attack, "
        f"{md['flagged']} flagged."
        + (" Z-score threshold 3.0." if "Z-score" in detector_name else "")
    )
    suspect = view.suspect_false_alarms(rows, day)
    if suspect is not None:
        st.caption(
            f"{suspect} of the false alarms fall in the outlined suspect window "
            "(15:05-15:40): 192.168.10.8 port-scans the network there, but "
            "99.98% of its flows are labeled BENIGN, so these are likely real "
            "detections."
        )

    st.plotly_chart(view.day_figure(rows, feature_set, day),
                    use_container_width=True)

    st.subheader("Recall per attack type")
    table = view.recall_by_type(rows)
    if table.empty:
        st.info(f"No attack minutes on {day}.")
    else:
        st.dataframe(table, hide_index=True, use_container_width=False,
                     column_config={"recall": st.column_config.NumberColumn(format="%.2f")})

    with st.expander("How this view works"):
        st.markdown(
            "- Flows are grouped into 1-minute rows. Each detector trains on "
            "Monday (no attacks) and flags minutes on the chosen day, the same "
            "setup as `python -m realdata.evaluate`.\n"
            "- **Red dots** are flagged minutes. **Shaded bands** are minutes "
            "with at least one flow labeled as an attack, coloured by type.\n"
            "- **old** features are minute totals. **new** adds the busiest "
            "single source per minute (its flows, destination ports, "
            "destination IPs and failed/short flows) and log-scales bytes "
            "and packets before detection. Charts show the raw values.\n"
            "- On Thursday the **dashed orange box** marks 15:05-15:40, a port "
            "scan by 192.168.10.8 that the dataset labels BENIGN."
        )
