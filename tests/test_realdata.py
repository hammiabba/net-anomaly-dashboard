"""Tests for the CIC-IDS2017 loader, aggregation and evaluation, on tiny fake CSVs."""

import numpy as np
import pandas as pd
import pytest

from realdata.cicids import (
    ALL_FEATURE_COLUMNS, FEATURE_COLUMNS, SOURCE_FEATURE_COLUMNS,
    aggregate_minutes, clean_label, data_dir_from_env, is_failed_or_short,
    load_all, load_file, log_scale, parse_timestamps,
)
from realdata.evaluate import (
    FALLBACK_DATA_DIR, alarms_in_window, compare_feature_sets, default_data_dir, equal_alarm_comparison, evaluate_minutes,
    flag_with_alarm_budget, load_minutes, select_features,
)
from realdata.window import inspect_window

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


def _flows(rows):
    """rows: (time, src, dst_ip, dst_port, fwd_pkts, bwd_pkts, fwd_bytes, bwd_bytes, label)"""
    cols = ["Timestamp", "Source IP", "Destination IP", "Destination Port",
            "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Label"]
    df = pd.DataFrame(rows, columns=cols)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["Flow Duration"] = 1
    df["SYN Flag Count"] = 0
    return df


def test_is_failed_or_short():
    bytes_ = pd.Series([0, 0, 500, 500, 500])
    packets = pd.Series([1, 10, 2, 3, 40])
    assert is_failed_or_short(bytes_, packets).tolist() == [True, True, True, False, False]


def test_source_features_pick_the_busiest_source():
    rows = [
        # minute 1: a scanner hits 4 ports on 2 hosts with short flows, plus
        # one normal web flow from another machine
        ("2017-07-06 10:00:01", "scan", "h1", 21, 1, 1, 0, 0, "BENIGN"),
        ("2017-07-06 10:00:02", "scan", "h1", 22, 1, 1, 0, 0, "BENIGN"),
        ("2017-07-06 10:00:03", "scan", "h2", 23, 1, 0, 0, 0, "BENIGN"),
        ("2017-07-06 10:00:04", "scan", "h2", 25, 1, 1, 0, 0, "BENIGN"),
        ("2017-07-06 10:00:05", "web", "srv", 443, 10, 10, 900, 9000, "BENIGN"),
        # minute 2: two quiet sources; one has more flows, the other more
        # destination IPs, so the maxes come from different sources
        ("2017-07-06 10:01:00", "a", "srv", 80, 5, 5, 100, 100, "BENIGN"),
        ("2017-07-06 10:01:10", "a", "srv", 80, 5, 5, 100, 100, "BENIGN"),
        ("2017-07-06 10:01:20", "a", "srv", 80, 5, 5, 100, 100, "BENIGN"),
        ("2017-07-06 10:01:30", "b", "x1", 80, 5, 5, 100, 100, "BENIGN"),
        ("2017-07-06 10:01:40", "b", "x2", 80, 5, 5, 0, 0, "BENIGN"),
    ]
    m = aggregate_minutes(_flows(rows))
    assert set(SOURCE_FEATURE_COLUMNS) <= set(m.columns)
    first, second = m.iloc[0], m.iloc[1]
    assert first["max_src_flow_count"] == 4
    assert first["max_src_unique_dst_ports"] == 4
    assert first["max_src_unique_dst_ips"] == 2
    assert first["max_src_failed_flows"] == 4
    # the minute totals see 5 flows from 2 sources: nothing stands out there
    assert first["flow_count"] == 5 and first["unique_src_ips"] == 2

    assert second["max_src_flow_count"] == 3       # from a
    assert second["max_src_unique_dst_ips"] == 2   # from b
    assert second["max_src_unique_dst_ports"] == 1
    assert second["max_src_failed_flows"] == 1     # b's empty flow
    assert m[SOURCE_FEATURE_COLUMNS].dtypes.eq(float).all()


def test_source_features_on_fake_csv(fake_csv):
    m = aggregate_minutes(load_all(fake_csv.parent, verbose=False))
    first = m.iloc[0]
    # 1.1.1.2 has two flows (ports 443 and 22), both to 10.0.0.1
    assert first["max_src_flow_count"] == 2
    assert first["max_src_unique_dst_ports"] == 2
    assert first["max_src_unique_dst_ips"] == 1
    # 1.1.1.2: 443 flow has 2 packets, 22 flow has 1 packet -> both short
    assert first["max_src_failed_flows"] == 2


def test_log_scale_only_touches_byte_packet_columns():
    X = pd.DataFrame({"total_bytes": [0.0, np.e - 1, 1e9],
                      "total_packets": [9.0, 99.0, 0.0],
                      "flow_count": [5.0, 6.0, 7.0]})
    out = log_scale(X)
    assert out["total_bytes"].tolist() == pytest.approx([0.0, 1.0, np.log1p(1e9)])
    assert out["total_packets"].tolist() == pytest.approx(np.log1p([9, 99, 0]))
    assert out["flow_count"].tolist() == [5.0, 6.0, 7.0]
    assert X["total_bytes"].iloc[2] == 1e9  # input not modified
    assert list(log_scale(X[["flow_count"]]).columns) == ["flow_count"]


def test_select_features():
    m = pd.DataFrame({c: [10.0] for c in ALL_FEATURE_COLUMNS})
    m["attack_type"] = "BENIGN"
    old, new = select_features(m, "old"), select_features(m, "new")
    assert list(old.columns) == FEATURE_COLUMNS
    assert list(new.columns) == ALL_FEATURE_COLUMNS
    assert old["total_bytes"].iloc[0] == 10.0
    assert new["total_bytes"].iloc[0] == pytest.approx(np.log1p(10.0))
    with pytest.raises(ValueError):
        select_features(m, "nope")


def _minutes_with_quiet_attack(seed=0):
    """Minute totals stay normal during the attack; only the busiest source
    changes, like one machine quietly trying many ports."""
    rng = np.random.default_rng(seed)
    idx = (list(pd.date_range("2017-07-03 09:00", periods=300, freq="min"))
           + list(pd.date_range("2017-07-04 09:00", periods=150, freq="min")))
    n = len(idx)
    m = pd.DataFrame(index=pd.DatetimeIndex(idx, name="minute"))
    for c in FEATURE_COLUMNS:
        m[c] = rng.normal(1000, 50, n)
    for c in SOURCE_FEATURE_COLUMNS:
        m[c] = rng.normal(20, 2, n)
    m["day"] = m.index.day_name()
    m["attack_type"] = "BENIGN"
    attack = np.zeros(n, bool)
    attack[-20:] = True
    m.loc[attack, "max_src_unique_dst_ports"] = 200.0
    m.loc[attack, "max_src_failed_flows"] = 150.0
    m.loc[attack, "attack_type"] = "SSH-Patator"
    m["is_attack"] = attack.astype(int)
    return m


def test_new_features_catch_quiet_attack_old_ones_miss():
    by_set = compare_feature_sets(_minutes_with_quiet_attack())
    assert set(by_set) == {"old", "new"}
    for det in ("zscore_raw", "zscore_robust"):
        assert by_set["old"][det]["recall_by_type"]["SSH-Patator"] <= 0.1
        assert by_set["new"][det]["recall_by_type"]["SSH-Patator"] == 1.0
    assert by_set["new"]["_meta"]["feature_set"] == "new"


def test_load_minutes_rebuilds_stale_cache(fake_csv, tmp_path):
    cache = tmp_path / "minutes.pkl"
    stale = aggregate_minutes(load_all(fake_csv.parent, verbose=False))
    stale.drop(columns=SOURCE_FEATURE_COLUMNS).to_pickle(cache)
    m = load_minutes(fake_csv.parent, cache=cache, verbose=False)
    assert set(ALL_FEATURE_COLUMNS) <= set(m.columns)
    assert set(ALL_FEATURE_COLUMNS) <= set(pd.read_pickle(cache).columns)


def test_flag_with_alarm_budget():
    scores = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 1.0])
    y = np.array([1, 0, 1, 0, 0, 1])
    # budget 1: benign scores 8, 6, 5 -> threshold just below 8 is 6
    assert flag_with_alarm_budget(scores, y, 1).tolist() == [1, 1, 1, 0, 0, 0]
    assert flag_with_alarm_budget(scores, y, 0).tolist() == [1, 0, 0, 0, 0, 0]
    assert flag_with_alarm_budget(scores, y, 3).tolist() == [1] * 6
    # ties at the cut are not flagged, so the budget is never exceeded
    tied = np.array([5.0, 5.0, 5.0, 9.0])
    pred = flag_with_alarm_budget(tied, np.array([0, 0, 0, 1]), 1)
    assert pred.tolist() == [0, 0, 0, 1]
    with pytest.raises(ValueError):
        flag_with_alarm_budget(scores, y, -1)


def test_equal_alarm_comparison():
    by_set = compare_feature_sets(_minutes_with_quiet_attack())
    eq = equal_alarm_comparison(by_set)
    assert eq["_budget"] == by_set["old"]["zscore_robust"]["false_alarms"]
    for fs in ("old", "new"):
        for r in eq[fs].values():
            assert r["false_alarms"] <= eq["_budget"]
    assert eq["new"]["zscore_robust"]["recall_by_type"]["SSH-Patator"] == 1.0
    assert eq["new"]["zscore_robust"]["recall"] >= eq["old"]["zscore_robust"]["recall"]

    eq5 = equal_alarm_comparison(by_set, budget=5)
    assert eq5["_budget"] == 5
    assert all(r["false_alarms"] <= 5 for r in eq5["new"].values())
    # one feature set only: budget falls back to that set's robust Z
    only_new = {"new": by_set["new"]}
    assert (equal_alarm_comparison(only_new)["_budget"]
            == by_set["new"]["zscore_robust"]["false_alarms"])


def _scan_flows():
    rows = [
        # scanner: 3 ports on 2 hosts at 15:05, 2 more at 15:06; one labeled
        ("2017-07-06 15:05:01", "scan", "h1", 21, 1, 1, 0, 0, "BENIGN"),
        ("2017-07-06 15:05:02", "scan", "h1", 22, 1, 1, 0, 0, "BENIGN"),
        ("2017-07-06 15:05:03", "scan", "h2", 23, 1, 1, 0, 0, "Infiltration"),
        ("2017-07-06 15:06:59", "scan", "h2", 25, 1, 1, 0, 0, "BENIGN"),
        ("2017-07-06 15:06:30", "scan", "h2", 80, 5, 5, 100, 900, "BENIGN"),
        # another machine, one port only
        ("2017-07-06 15:05:10", "web", "srv", 443, 10, 10, 900, 9000, "BENIGN"),
        # outside the window
        ("2017-07-06 15:07:00", "scan", "h3", 99, 1, 1, 0, 0, "BENIGN"),
        ("2017-07-06 15:04:59", "scan", "h3", 98, 1, 1, 0, 0, "BENIGN"),
    ]
    return _flows(rows)


def test_inspect_window_summarizes_one_source():
    info = inspect_window(_scan_flows(), "2017-07-06 15:05", "2017-07-06 15:06",
                          source="scan")
    assert info["window_flows"] == 6 and info["source_flows"] == 5  # end inclusive
    assert info["labels"] == {"BENIGN": 4, "Infiltration": 1}
    assert info["benign_share"] == pytest.approx(0.8)
    assert info["unique_dst_ports"] == 5 and info["unique_dst_ips"] == 2
    assert info["failed_short_share"] == pytest.approx(0.8)
    pm = info["per_minute"]
    assert pm["flows"].tolist() == [3, 2]
    assert pm["unique_dst_ports"].tolist() == [3, 2]
    assert pm["benign"].tolist() == [2, 2]
    assert info["median_ports_per_minute"] == 2.5


def test_inspect_window_picks_busiest_source_and_validates():
    flows = _scan_flows()
    assert inspect_window(flows, "2017-07-06 15:05", "2017-07-06 15:06")["source"] == "scan"
    with pytest.raises(ValueError):
        inspect_window(flows, "2017-07-06 15:06", "2017-07-06 15:05")
    with pytest.raises(ValueError):
        inspect_window(flows, "2017-07-06 09:00", "2017-07-06 09:10")
    with pytest.raises(ValueError):
        inspect_window(flows, "2017-07-06 15:05", "2017-07-06 15:06", source="nobody")


def test_alarms_in_window():
    m = _minutes_with_quiet_attack()
    # make 5 benign Tuesday minutes look like a burst every detector flags
    burst = pd.date_range("2017-07-04 10:00", periods=5, freq="min")
    m.loc[burst, FEATURE_COLUMNS] *= 10
    by_set = compare_feature_sets(m)
    win = alarms_in_window(by_set, "2017-07-04 09:58", "2017-07-04 10:04")
    assert win["_benign_minutes"] == 7  # 09:58-10:04 inclusive, all benign
    for fs in ("old", "new"):
        for name, n in win[fs].items():
            assert n <= by_set[fs][name]["false_alarms"]
        assert win[fs]["zscore_raw"] == 5 and win[fs]["zscore_robust"] == 5
    # a window with no test minutes counts nothing
    empty = alarms_in_window(by_set, "2017-07-03 09:00", "2017-07-03 09:30")
    assert empty["_benign_minutes"] == 0
    assert all(v == 0 for v in empty["old"].values())


def test_data_dir_from_env_prefers_cicids_path():
    assert data_dir_from_env({"CICIDS_PATH": "/a", "CICIDS_DIR": "/b"}) == ("CICIDS_PATH", "/a")
    assert data_dir_from_env({"CICIDS_DIR": "/b"}) == ("CICIDS_DIR", "/b")
    assert data_dir_from_env({"CICIDS_PATH": "  ", "CICIDS_DIR": "/b"}) == ("CICIDS_DIR", "/b")
    assert data_dir_from_env({"CICIDS_PATH": " /a "}) == ("CICIDS_PATH", "/a")
    assert data_dir_from_env({}) is None


def test_evaluate_default_data_dir():
    assert default_data_dir({"CICIDS_PATH": "/a", "CICIDS_DIR": "/b"}) == "/a"
    assert default_data_dir({"CICIDS_DIR": "/b"}) == "/b"
    assert default_data_dir({}) == FALLBACK_DATA_DIR
