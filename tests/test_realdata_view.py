"""Tests for the CIC-IDS2017 dashboard helpers (realdata/view.py)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from realdata import view
from realdata.cicids import ALL_FEATURE_COLUMNS, SOURCE_FEATURE_COLUMNS
from realdata.evaluate import evaluate_minutes


def _minutes(seed=0):
    """Monday benign; Tuesday and Thursday with attacks that only show in the
    per-source features, plus a gap inside one attack run."""
    rng = np.random.default_rng(seed)
    days = {"Monday": "2017-07-03", "Tuesday": "2017-07-04", "Thursday": "2017-07-06"}
    frames = []
    for day, date in days.items():
        idx = pd.date_range(f"{date} 09:00", f"{date} 16:59", freq="min")
        f = pd.DataFrame(rng.normal(100, 5, (len(idx), len(ALL_FEATURE_COLUMNS))),
                         index=idx, columns=ALL_FEATURE_COLUMNS)
        f["attack_type"] = "BENIGN"
        frames.append(f)
    m = pd.concat(frames)
    m.index.name = "minute"

    def attack(start, end, kind):
        sel = (m.index >= start) & (m.index <= end)
        m.loc[sel, "attack_type"] = kind
        m.loc[sel, SOURCE_FEATURE_COLUMNS] = 1000.0

    attack("2017-07-04 10:00", "2017-07-04 10:09", "SSH-Patator")
    attack("2017-07-04 10:12", "2017-07-04 10:14", "SSH-Patator")  # 2-minute gap
    attack("2017-07-04 10:15", "2017-07-04 10:16", "FTP-Patator")  # back-to-back, new type
    attack("2017-07-06 10:00", "2017-07-06 10:04", "Web Attack - XSS")
    # mislabeled scan inside the suspect window: looks like an attack, labeled benign
    scan = (m.index >= "2017-07-06 15:10") & (m.index <= "2017-07-06 15:14")
    m.loc[scan, SOURCE_FEATURE_COLUMNS] = 1000.0
    m["is_attack"] = (m["attack_type"] != "BENIGN").astype(int)
    m["day"] = m.index.day_name()
    return m


def test_resolve_data_dir_prefers_override_then_env():
    env = {view.ENV_VAR: "/data/from-env"}
    assert view.resolve_data_dir("/data/typed", env) == Path("/data/typed")
    assert view.resolve_data_dir("", env) == Path("/data/from-env")
    assert view.resolve_data_dir("   ", env) == Path("/data/from-env")
    assert view.resolve_data_dir(None, {}) is None
    assert view.resolve_data_dir("", {view.ENV_VAR: " "}) is None
    assert view.resolve_data_dir("~/x", {}) == Path("~/x").expanduser()
    # older variable name still works, but CICIDS_PATH wins
    assert view.resolve_data_dir("", {"CICIDS_DIR": "/old"}) == Path("/old")
    both = {"CICIDS_PATH": "/new", "CICIDS_DIR": "/old"}
    assert view.resolve_data_dir("", both) == Path("/new")
    assert view.resolve_data_dir("/typed", both) == Path("/typed")


def test_missing_data_message_explains_download():
    msg = view.missing_data_message()
    assert view.DATASET_URL in msg and view.ENV_VAR in msg
    assert "GeneratedLabelledFlows" in msg


def test_build_detector_names():
    for name in view.DETECTORS:
        assert view.build_detector(name) is not None
    assert view.build_detector("Robust Z-score").robust is True
    assert view.build_detector("Isolation Forest", contamination=0.12).contamination == 0.12
    with pytest.raises(ValueError):
        view.build_detector("nope")


def test_detect_day_and_metrics():
    m = _minutes()
    det = view.train_detector(m, "Robust Z-score", "new")
    rows = view.detect_day(m, "Tuesday", det, "new")
    assert (rows["day"] == "Tuesday").all() and set(rows["predicted"]) <= {0, 1}
    md = view.day_metrics(rows)
    assert md["attack_minutes"] == 15 and md["minutes"] == len(rows)
    assert md["recall"] == 1.0
    assert md["false_alarms"] == md["flagged"] - 15

    old = view.day_metrics(view.detect_day(
        m, "Tuesday", view.train_detector(m, "Robust Z-score", "old"), "old"))
    assert old["recall"] < 0.2  # minute totals don't show these attacks

    table = view.recall_by_type(rows)
    assert list(table["attack type"]) == ["SSH-Patator", "FTP-Patator"]
    assert list(table["minutes"]) == [13, 2]
    assert table["recall"].tolist() == [1.0, 1.0]

    with pytest.raises(ValueError):
        view.detect_day(m, "Monday", det, "new")
    with pytest.raises(ValueError):
        view.detect_day(m, "Friday", det, "new")  # no Friday rows here


def test_day_numbers_add_up_to_the_evaluation():
    m = _minutes()
    full = evaluate_minutes(m, feature_set="new")["zscore_robust"]
    det = view.train_detector(m, "Robust Z-score", "new")
    days = [view.day_metrics(view.detect_day(m, d, det, "new"))
            for d in ("Tuesday", "Thursday")]
    assert sum(d["false_alarms"] for d in days) == full["false_alarms"]
    assert sum(d["flagged"] for d in days) == full["flagged"]


def test_recall_by_type_with_no_attacks():
    rows = _minutes()
    rows = rows[rows["day"] == "Monday"].assign(predicted=0)
    assert view.recall_by_type(rows).empty


def test_attack_periods_keep_gaps_and_split_types():
    m = _minutes()
    periods = view.attack_periods(m[m["day"] == "Tuesday"])
    ts = pd.Timestamp
    assert periods == [
        (ts("2017-07-04 10:00"), ts("2017-07-04 10:10"), "SSH-Patator"),
        (ts("2017-07-04 10:12"), ts("2017-07-04 10:15"), "SSH-Patator"),
        (ts("2017-07-04 10:15"), ts("2017-07-04 10:17"), "FTP-Patator"),
    ]
    merged = view.attack_periods(m[m["day"] == "Tuesday"], gap=pd.Timedelta(minutes=5))
    assert merged[0] == (ts("2017-07-04 10:00"), ts("2017-07-04 10:15"), "SSH-Patator")
    assert view.attack_periods(m[m["day"] == "Monday"]) == []


def test_suspect_window_only_on_thursday():
    assert view.suspect_window("Tuesday") is None
    start, end = view.suspect_window("Thursday")
    assert start == pd.Timestamp("2017-07-06 15:05")
    assert end == pd.Timestamp("2017-07-06 15:41")  # 15:40 included

    m = _minutes()
    det = view.train_detector(m, "Robust Z-score", "new")
    thu = view.detect_day(m, "Thursday", det, "new")
    inside = (thu.index >= start) & (thu.index < end)
    expected = int(((thu["predicted"] == 1) & (thu["is_attack"] == 0) & inside).sum())
    assert view.suspect_false_alarms(thu, "Thursday") == expected
    assert expected >= 5  # at least the five fake scan minutes
    scan = (thu.index >= "2017-07-06 15:10") & (thu.index <= "2017-07-06 15:14")
    assert thu.loc[scan, "predicted"].all()
    tue = view.detect_day(m, "Tuesday", det, "new")
    assert view.suspect_false_alarms(tue, "Tuesday") is None


def test_day_figure_marks_detections_attacks_and_suspect_window():
    m = _minutes()
    det = view.train_detector(m, "Isolation Forest", "new", contamination=0.05)
    thu = view.detect_day(m, "Thursday", det, "new")
    fig = view.day_figure(thu, "new", "Thursday")
    names = [t.name for t in fig.data]
    assert "detected" in names
    assert "attack: Web Attack - XSS" in names and "suspect window" in names
    texts = [a.text for a in fig.layout.annotations]
    assert "Web Attack - XSS" in texts and view.SUSPECT_LABEL in texts
    assert "Busiest source: destination ports" in texts  # subplot title
    dashed = [s for s in fig.layout.shapes if s.line.dash == "dash"]
    assert dashed and all(s.line.color == view.SUSPECT_COLOR for s in dashed)

    detected = fig.data[1]
    assert len(detected.x) == int(thu["predicted"].sum())

    det_old = view.train_detector(m, "Isolation Forest", "old", contamination=0.05)
    tue = view.detect_day(m, "Tuesday", det_old, "old")
    fig = view.day_figure(tue, "old", "Tuesday")
    assert "suspect window" not in [t.name for t in fig.data]
    assert not [s for s in fig.layout.shapes if s.line.dash == "dash"]
    assert "Busiest source: flows" not in [a.text for a in fig.layout.annotations]
