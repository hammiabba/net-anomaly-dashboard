"""Tests for the CIC-IDS2017 loader, aggregation and evaluation, on tiny fake CSVs."""

import numpy as np
import pandas as pd
import pytest

from realdata.cicids import (
    FEATURE_COLUMNS, aggregate_minutes, clean_label, load_all, load_file,
    parse_timestamps,
)
from realdata.evaluate import evaluate_minutes

# Same quirks as the real files: leading spaces in names, a duplicated-ish
# extra column we don't use, 12-hour clock without AM/PM, Infinity / NaN
# rates, and a cp1252 dash (0x96) in a label.
HEADER = (
    "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Protocol,"
    " Timestamp, Flow Duration, Total Fwd Packets, Total Backward Packets,"
    "Total Length of Fwd Packets, Total Length of Bwd Packets,Flow Bytes/s,"
    " Flow Packets/s, SYN Flag Count, Label"
)


def _row(src, dport, ts, dur, fp, bp, fb, bb, bps, pps, syn, label):
    return f"x,{src},1,10.0.0.1,{dport},6,{ts},{dur},{fp},{bp},{fb},{bb},{bps},{pps},{syn},{label}"


@pytest.fixture
def fake_csv(tmp_path):
    rows = [
        _row("1.1.1.1", 80, "6/7/2017 9:00", 100, 2, 1, 10, 5, "Infinity", "Infinity", 1, "BENIGN"),
        _row("1.1.1.2", 443, "6/7/2017 9:00", 300, 1, 1, 20, 0, "NaN", "", 0, "BENIGN"),
        _row("1.1.1.2", 22, "6/7/2017 9:00", 200, 1, 0, 5, 0, "100.5", "3", 1,
             "Web Attack \x96 Brute Force"),
        _row("1.1.1.3", 80, "6/7/2017 3:30", 50, 4, 4, 1, 1, "1", "1", 2, "BENIGN"),
    ]
    body = HEADER + "\n" + "\n".join(rows) + "\n" + ",,,,,,,,,,,,,,,\n" * 3
    path = tmp_path / "Thursday-fake.csv"
    path.write_bytes(body.encode("latin-1"))
    return path


def test_load_file_handles_quirks(fake_csv):
    df, summary = load_file(fake_csv)
    assert "Source IP" in df.columns and "Label" in df.columns  # spaces stripped
    assert len(df) == 4 and summary["dropped_empty"] == 3
    assert "Web Attack - Brute Force" in set(df["Label"])
    assert df["Flow Bytes/s"].isna().sum() == 2  # Infinity + NaN
    assert not np.isinf(df["Flow Packets/s"]).any()
    assert summary["infinite_rates"] == 2
    # 3:30 has no AM/PM; capture is 8-17, so it is 15:30.
    assert df["Timestamp"].iloc[3] == pd.Timestamp("2017-07-06 15:30")
    assert df["Timestamp"].iloc[0] == pd.Timestamp("2017-07-06 09:00")


def test_parse_timestamps_mixed_formats():
    ts = parse_timestamps(pd.Series(["03/07/2017 08:55:58", "03/07/2017 01:10:00",
                                     "4/7/2017 12:05", "4/7/2017 5:00", "garbage"]))
    assert ts.iloc[0] == pd.Timestamp("2017-07-03 08:55:58")  # day-first
    assert ts.iloc[1] == pd.Timestamp("2017-07-03 13:10:00")
    assert ts.iloc[2] == pd.Timestamp("2017-07-04 12:05")      # noon stays
    assert ts.iloc[3] == pd.Timestamp("2017-07-04 17:00")
    assert pd.isna(ts.iloc[4])


def test_clean_label():
    assert clean_label("Web Attack \x96 XSS") == "Web Attack - XSS"
    assert clean_label("Web Attack � Sql Injection") == "Web Attack - Sql Injection"
    assert clean_label(" BENIGN ") == "BENIGN"


def test_aggregate_minutes(fake_csv):
    minutes = aggregate_minutes(load_all(fake_csv.parent, verbose=False))
    assert list(minutes.index) == [pd.Timestamp("2017-07-06 09:00"),
                                   pd.Timestamp("2017-07-06 15:30")]
    first = minutes.iloc[0]
    assert first["flow_count"] == 3
    assert first["total_bytes"] == 10 + 5 + 20 + 0 + 5 + 0
    assert first["total_packets"] == 3 + 2 + 1
    assert first["unique_src_ips"] == 2
    assert first["unique_dst_ports"] == 3
    assert first["mean_flow_duration"] == pytest.approx(200.0)
    assert first["syn_flag_count"] == 2
    assert first["is_attack"] == 1 and first["attack_type"] == "Web Attack - Brute Force"
    assert minutes.iloc[1]["is_attack"] == 0 and minutes.iloc[1]["attack_type"] == "BENIGN"
    assert set(FEATURE_COLUMNS) <= set(minutes.columns)
    assert (minutes["day"] == "Thursday").all()


def test_attack_type_is_most_common_attack_label():
    flows = pd.DataFrame({
        "Timestamp": pd.to_datetime(["2017-07-05 10:00:05"] * 4),
        "Source IP": ["a", "b", "c", "d"], "Destination IP": ["z"] * 4,
        "Destination Port": [1, 2, 3, 4],
        "Flow Duration": [1, 1, 1, 1], "Total Fwd Packets": [1] * 4,
        "Total Backward Packets": [0] * 4, "Total Length of Fwd Packets": [1] * 4,
        "Total Length of Bwd Packets": [0] * 4, "SYN Flag Count": [0] * 4,
        "Label": ["BENIGN", "DoS Hulk", "DoS Hulk", "Heartbleed"],
    })
    m = aggregate_minutes(flows)
    assert m.iloc[0]["attack_type"] == "DoS Hulk"


def test_evaluate_minutes_on_synthetic_minutes():
    rng = np.random.default_rng(0)
    idx_mon = pd.date_range("2017-07-03 09:00", periods=200, freq="min")
    idx_tue = pd.date_range("2017-07-04 09:00", periods=100, freq="min")
    base = lambda n: pd.DataFrame(rng.normal(100, 5, (n, len(FEATURE_COLUMNS))),
                                  columns=FEATURE_COLUMNS)
    mon, tue = base(200).set_index(idx_mon), base(100).set_index(idx_tue)
    tue.iloc[:10] *= 10  # obvious attack minutes
    for df in (mon, tue):
        df["attack_type"] = "BENIGN"
    tue.iloc[:10, tue.columns.get_loc("attack_type")] = "DDoS"
    minutes = pd.concat([mon, tue])
    minutes["is_attack"] = (minutes["attack_type"] != "BENIGN").astype(int)
    minutes["day"] = minutes.index.day_name()

    res = evaluate_minutes(minutes)
    assert res["_meta"]["n_train"] == 200 and res["_meta"]["n_attack_test"] == 10
    for name in ("zscore_raw", "zscore_robust", "iforest_c0.05"):
        assert res[name]["recall_by_type"]["DDoS"] == 1.0
        assert res[name]["recall"] == 1.0

    bad = minutes.copy()
    bad.loc[bad["day"] == "Monday", "is_attack"] = 1
    with pytest.raises(ValueError):
        evaluate_minutes(bad)
