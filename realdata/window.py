"""Look at what one source IP does in a time window, at the flow level.

Used to check suspicious windows, e.g. Thursday 15:05-15:40, where
192.168.10.8 port-scans the internal network while almost all of its flows
are labeled BENIGN:

    python -m realdata.evaluate --inspect-window "2017-07-06 15:05" "2017-07-06 15:40" \\
        --source 192.168.10.8

Both ends are whole minutes and inclusive (15:40 covers 15:40:00-15:40:59).
Without ``--source`` the source with the most unique destination ports in the
window is picked.
"""

from __future__ import annotations

import pandas as pd

from .cicids import BENIGN, is_failed_or_short


def inspect_window(flows: pd.DataFrame, start, end,
                   source: str | None = None) -> dict:
    """Summarize ``source``'s flows between ``start`` and ``end`` (minutes,
    both inclusive)."""
    start = pd.Timestamp(start).floor("min")
    stop = pd.Timestamp(end).floor("min") + pd.Timedelta(minutes=1)
    if stop <= start:
        raise ValueError("end must not be before start")
    win = flows[(flows["Timestamp"] >= start) & (flows["Timestamp"] < stop)]
    if win.empty:
        raise ValueError(f"no flows between {start} and {stop}")
    if source is None:
        source = win.groupby("Source IP")["Destination Port"].nunique().idxmax()

    src = win[win["Source IP"] == source]
    if src.empty:
        raise ValueError(f"no flows from {source} in the window")
    packets = src["Total Fwd Packets"] + src["Total Backward Packets"]
    bytes_ = src["Total Length of Fwd Packets"] + src["Total Length of Bwd Packets"]
    labels = src["Label"].value_counts()
    minute = src["Timestamp"].dt.floor("min")
    per_minute = src.groupby(minute).agg(
        flows=("Label", "size"),
        unique_dst_ports=("Destination Port", "nunique"),
        benign=("Label", lambda s: int((s == BENIGN).sum())),
    )
    per_minute.index.name = "minute"
    return {
        "source": source,
        "start": start,
        "end": stop - pd.Timedelta(minutes=1),
        "window_flows": len(win),
        "source_flows": len(src),
        "labels": labels.to_dict(),
        "benign_share": float(labels.get(BENIGN, 0) / len(src)),
        "unique_dst_ports": int(src["Destination Port"].nunique()),
        "unique_dst_ips": int(src["Destination IP"].nunique()),
        "median_ports_per_minute": float(per_minute["unique_dst_ports"].median()),
        "failed_short_share": float(is_failed_or_short(bytes_, packets).mean()),
        "per_minute": per_minute,
    }


def print_window(info: dict, show_minutes: bool = True) -> None:
    labels = ", ".join(f"{k}={v:,}" for k, v in info["labels"].items())
    print(f"\nsource {info['source']}, "
          f"{info['start']:%a %Y-%m-%d %H:%M} -> {info['end']:%H:%M} (inclusive)")
    print(f"  flows from this source: {info['source_flows']:,} "
          f"of {info['window_flows']:,} in the window")
    print(f"  labels: {labels}")
    print(f"  labeled BENIGN: {info['benign_share']:.2%}")
    print(f"  unique destination ports: {info['unique_dst_ports']:,} "
          f"(median {info['median_ports_per_minute']:.0f} per minute)")
    print(f"  unique destination IPs: {info['unique_dst_ips']:,}")
    print(f"  failed/short flows: {info['failed_short_share']:.0%}")
    if show_minutes:
        print("\n" + info["per_minute"].to_string())
