"""Run the Streamlit dashboard headless with streamlit.testing.

Synthetic mode is pinned to the numbers it showed before the data-source
switch existed. CIC-IDS2017 mode runs on tiny fake CSVs.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
TIMEOUT = 120

HEADER = (
    "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Protocol,"
    " Timestamp, Flow Duration, Total Fwd Packets, Total Backward Packets,"
    "Total Length of Fwd Packets, Total Length of Bwd Packets,Flow Bytes/s,"
    " Flow Packets/s, SYN Flag Count, Label"
)


def _app(monkeypatch, cicids_path=None, var="CICIDS_PATH"):
    # clear both names so the machine's own settings can't leak in
    monkeypatch.delenv("CICIDS_PATH", raising=False)
    monkeypatch.delenv("CICIDS_DIR", raising=False)
    if cicids_path is not None:
        monkeypatch.setenv(var, str(cicids_path))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def _cic(at):
    at.sidebar.radio[0].set_value("CIC-IDS2017")
    at.run()
    assert not at.exception
    return at


def _metrics(at):
    return [(m.label, m.value) for m in at.metric]


# ------------------------------------------------------------- synthetic ---

def test_synthetic_is_default_and_unchanged(monkeypatch):
    at = _app(monkeypatch)
    assert at.sidebar.radio[0].label == "Data source"
    assert at.sidebar.radio[0].value == "Synthetic"
    assert _metrics(at) == [
        ("Data points", "4,320"), ("Anomalies detected", "345"),
        ("Detection rate", "7.99%"), ("F1 vs. ground truth", "0.786"),
    ]
    assert at.caption[0].value.startswith("Precision 1.000 · Recall 0.648")
    assert len(at.dataframe) == 1  # alert table


def test_synthetic_options_unchanged(monkeypatch):
    at = _app(monkeypatch)
    at.sidebar.selectbox[0].set_value("zscore")
    at.sidebar.checkbox[0].check()  # remove daily pattern
    at.sidebar.checkbox[1].check()  # robust Z
    at.run()
    assert not at.exception
    assert _metrics(at) == [
        ("Data points", "4,320"), ("Anomalies detected", "519"),
        ("Detection rate", "12.01%"), ("F1 vs. ground truth", "0.774"),
    ]
    assert at.caption[0].value.startswith("Precision 0.695 · Recall 0.874")


# -------------------------------------------------------------- CIC mode ---

def test_cicids_without_path_explains_download(monkeypatch):
    at = _cic(_app(monkeypatch))
    assert len(at.info) == 1
    assert "GeneratedLabelledFlows" in at.info[0].value
    assert "CICIDS_PATH" in at.info[0].value
    assert not at.metric


def test_cicids_with_bad_path(monkeypatch, tmp_path):
    at = _cic(_app(monkeypatch))
    at.sidebar.text_input[0].input(str(tmp_path / "nothing-here")).run()
    assert not at.exception
    assert "No CSV files" in at.error[0].value
    assert not at.metric


def _fake_dataset(folder: Path) -> Path:
    """Monday benign; Thursday with a burst of short flows from one source
    (labeled XSS) and a labeled-benign scan inside the suspect window."""
    folder.mkdir()
    rows = []

    def flow(src, dst, port, day, hh, mm, pk_f=5, pk_b=5, b_f=500, b_b=500, label="BENIGN"):
        # 12-hour clock without AM/PM, like the real files
        h12 = hh - 12 if hh > 12 else hh
        rows.append(f"x,{src},1,{dst},{port},6,{day}/7/2017 {h12}:{mm:02d},10,"
                    f"{pk_f},{pk_b},{b_f},{b_b},1,1,0,{label}")

    for day in (3, 6):  # Monday, Thursday
        for hh in range(9, 17):
            for mm in range(0, 60, 3):
                for k in range(4):
                    flow(f"10.0.0.{k}", "10.0.1.1", 443, day, hh, mm)
    for mm in range(0, 10):  # Thursday 10:00-10:09: one source, many ports
        for port in range(60):
            flow("172.16.0.1", "10.0.1.50", 1000 + port, 6, 10, mm, 1, 1, 0, 0,
                 "Web Attack \x96 XSS")
    for mm in range(10, 15):  # Thursday 15:10-15:14: scan, labeled BENIGN
        for port in range(80):
            flow("192.168.10.8", "10.0.1.9", 2000 + port, 6, 15, mm, 1, 1, 0, 0)
    body = HEADER + "\n" + "\n".join(rows) + "\n"
    (folder / "fake.pcap_ISCX.csv").write_bytes(body.encode("latin-1"))
    return folder


@pytest.fixture(scope="module")
def fake_dir(tmp_path_factory):
    return _fake_dataset(tmp_path_factory.mktemp("cic") / "data")


def test_cicids_with_env_path(monkeypatch, fake_dir):
    at = _cic(_app(monkeypatch, fake_dir))
    assert "Using $CICIDS_PATH" in [c.value for c in at.caption]
    assert at.sidebar.selectbox[0].value == "Thursday"
    labels = [m.label for m in at.metric]
    assert labels == ["Precision", "Recall", "F1", "False alarms"]
    assert float(at.metric[1].value) == 1.0  # XSS burst caught (robust Z, new)
    captions = " ".join(c.value for c in at.caption)
    assert "suspect window" in captions
    table = at.dataframe[0].value
    assert list(table["attack type"]) == ["Web Attack - XSS"]
    assert table["recall"].iloc[0] == 1.0
    assert len(at.get("plotly_chart")) == 1


def test_cicids_with_fallback_env_var(monkeypatch, fake_dir):
    at = _cic(_app(monkeypatch, fake_dir, var="CICIDS_DIR"))
    assert not at.error and len(at.metric) == 4
    assert "Using $CICIDS_DIR" in [c.value for c in at.caption]


def test_cicids_text_box_overrides_env(monkeypatch, fake_dir, tmp_path):
    at = _cic(_app(monkeypatch, tmp_path / "wrong"))
    assert at.error  # env points nowhere
    at.sidebar.text_input[0].input(str(fake_dir)).run()
    assert not at.exception and not at.error
    assert len(at.metric) == 4
    assert "Using $CICIDS_PATH" not in [c.value for c in at.caption]


def test_cicids_switching_settings(monkeypatch, fake_dir):
    at = _cic(_app(monkeypatch, fake_dir))
    at.sidebar.selectbox[1].set_value("Isolation Forest").run()
    assert not at.exception
    assert at.sidebar.slider[0].label == "IF contamination"
    at.sidebar.slider[0].set_value(0.1)
    at.sidebar.radio[1].set_value("old")
    at.run()
    assert not at.exception and len(at.metric) == 4
    assert "Z-score threshold" not in " ".join(c.value for c in at.caption)

    at.sidebar.selectbox[0].set_value("Tuesday").run()  # no Tuesday rows
    assert not at.exception
    assert "Could not load" in at.error[0].value
