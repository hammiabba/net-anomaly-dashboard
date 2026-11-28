"""Compare the detectors on real CIC-IDS2017 traffic.

Trains every detector on Monday (all benign) and tests on Tuesday-Friday,
using 1-minute aggregates (see :func:`realdata.cicids.aggregate_minutes`).
Prints precision, recall, F1 and false alarms per detector, then recall per
attack type (share of that type's attack minutes that were flagged).

Example:
    python -m realdata.evaluate --data-dir ~/data/cicids2017
    python -m realdata.evaluate --cache /tmp/cicids_minutes.pkl   # faster reruns
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from detector.detectors import IsolationForestDetector, ZScoreDetector

from .cicids import BENIGN, FEATURE_COLUMNS, aggregate_minutes, load_all

DEFAULT_DATA_DIR = os.environ.get("CICIDS_DIR", "~/data/cicids2017")
TRAIN_DAY = "Monday"
CONTAMINATIONS = (0.01, 0.05, 0.10)


def build_detectors(z_threshold: float = 3.0,
                    contaminations=CONTAMINATIONS) -> dict:
    dets = {
        "zscore_raw": ZScoreDetector(threshold=z_threshold),
        "zscore_robust": ZScoreDetector(threshold=z_threshold, robust=True),
    }
    for c in contaminations:
        dets[f"iforest_c{c:g}"] = IsolationForestDetector(contamination=c)
    return dets


def evaluate_minutes(minutes: pd.DataFrame, z_threshold: float = 3.0,
                     contaminations=CONTAMINATIONS) -> dict:
    """Train on Monday rows, score the other days. Returns per-detector metrics."""
    train = minutes[minutes["day"] == TRAIN_DAY]
    test = minutes[minutes["day"] != TRAIN_DAY]
    if train.empty or test.empty:
        raise ValueError("need Monday rows to train and other days to test")
    if train["is_attack"].any():
        raise ValueError("Monday training data contains attack minutes")
    X_train, X_test = train[FEATURE_COLUMNS], test[FEATURE_COLUMNS]
    y = test["is_attack"].to_numpy()
    types = sorted(t for t in test["attack_type"].unique() if t != BENIGN)

    results = {}
    for name, det in build_detectors(z_threshold, contaminations).items():
        det.train(X_train)
        pred = det.predict(X_test)
        p, r, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0)
        results[name] = {
            "precision": float(p), "recall": float(r), "f1": float(f1),
            "false_alarms": int(((pred == 1) & (y == 0)).sum()),
            "flagged": int(pred.sum()),
            "recall_by_type": {
                t: float(pred[(test["attack_type"] == t).to_numpy()].mean())
                for t in types
            },
        }
    results["_meta"] = {
        "n_train": len(train), "n_test": len(test),
        "n_attack_test": int(y.sum()), "n_benign_test": int((y == 0).sum()),
        "minutes_by_type": test["attack_type"].value_counts().to_dict(),
    }
    return results


def print_report(results: dict) -> None:
    meta = results["_meta"]
    names = [k for k in results if k != "_meta"]
    print(f"\ntrain: Monday, {meta['n_train']} minutes (all benign)")
    print(f"test:  Tue-Fri, {meta['n_test']} minutes "
          f"({meta['n_attack_test']} attack, {meta['n_benign_test']} benign)\n")
    header = (f"{'detector':<16}{'precision':>10}{'recall':>8}{'f1':>7}"
              f"{'false alarms':>14}{'flagged':>9}")
    print(header)
    print("-" * len(header))
    for n in names:
        r = results[n]
        print(f"{n:<16}{r['precision']:>10.3f}{r['recall']:>8.3f}{r['f1']:>7.3f}"
              f"{r['false_alarms']:>14d}{r['flagged']:>9d}")

    print("\nrecall per attack type (share of that type's minutes flagged):")
    types = list(results[names[0]]["recall_by_type"])
    width = max(len(t) for t in types) + 2
    header = f"{'attack type':<{width}}{'min':>5}" + "".join(f"{n:>16}" for n in names)
    print(header)
    print("-" * len(header))
    for t in types:
        row = f"{t:<{width}}{meta['minutes_by_type'][t]:>5}"
        row += "".join(f"{results[n]['recall_by_type'][t]:>16.2f}" for n in names)
        print(row)


def load_minutes(data_dir: str | Path, cache: str | Path | None = None,
                 verbose: bool = True) -> pd.DataFrame:
    if cache and Path(cache).expanduser().exists():
        if verbose:
            print(f"using cached minutes from {cache}")
        return pd.read_pickle(Path(cache).expanduser())
    minutes = aggregate_minutes(load_all(data_dir, verbose=verbose))
    if cache:
        minutes.to_pickle(Path(cache).expanduser())
    return minutes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help="folder with the CIC-IDS2017 CSVs "
                             "(default: $CICIDS_DIR or ~/data/cicids2017)")
    parser.add_argument("--cache", default=None,
                        help="optional pickle path for the per-minute table "
                             "(keep it outside the repo)")
    parser.add_argument("--z-threshold", type=float, default=3.0)
    parser.add_argument("--contamination", type=float, nargs="+",
                        default=list(CONTAMINATIONS))
    args = parser.parse_args()

    minutes = load_minutes(args.data_dir, args.cache)
    results = evaluate_minutes(minutes, args.z_threshold, args.contamination)
    print_report(results)


if __name__ == "__main__":
    main()
