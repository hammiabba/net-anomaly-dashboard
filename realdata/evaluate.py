"""Compare the detectors on real CIC-IDS2017 traffic.

Trains every detector on Monday (all benign) and tests on Tuesday-Friday,
using 1-minute aggregates (see :func:`realdata.cicids.aggregate_minutes`).
Prints precision, recall, F1 and false alarms per detector, then recall per
attack type (share of that type's attack minutes that were flagged).

Two feature sets are compared side by side:

- ``old``: minute totals only, raw values.
- ``new``: minute totals plus per-source-IP features (busiest source per
  minute), with byte/packet totals log-scaled.

Example:
    python -m realdata.evaluate --data-dir ~/data/cicids2017
    CICIDS_PATH=/path/to/csvs python -m realdata.evaluate         # same, via env
    python -m realdata.evaluate --features new                    # one set only
    python -m realdata.evaluate --alarm-budget 100                # equal-alarm check
    python -m realdata.evaluate --inspect-window "2017-07-06 15:05" "2017-07-06 15:40" \
        --source 192.168.10.8                                     # one source, flow level

Equal-false-alarm check: a detector that flags more minutes catches more
attacks but also raises more false alarms, so comparing recall at each
detector's default threshold mixes the two. The check moves every
detector's threshold until it raises the same number of false alarms (by
default, as many as robust Z on the old features) and compares recall
there. The threshold is chosen using the test labels, so this is a way to
compare feature sets fairly, not a setting you could deploy.

Suspect window: Thursday 15:05-15:40 holds a port scan by 192.168.10.8 whose
flows are almost all labeled BENIGN (see ``--inspect-window``). The report
counts how many of each detector's false alarms fall in that window; those
are likely real detections. ``--suspect-window START END`` checks another.
    python -m realdata.evaluate --cache /tmp/cicids_minutes.pkl   # faster reruns
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from detector.detectors import IsolationForestDetector, ZScoreDetector

from .cicids import (
    ALL_FEATURE_COLUMNS, BENIGN, FEATURE_COLUMNS, aggregate_minutes,
    data_dir_from_env, load_all, log_scale,
)
from .window import inspect_window, print_window

FALLBACK_DATA_DIR = "~/data/cicids2017"


def default_data_dir(env=None) -> str:
    """``$CICIDS_PATH``, else ``$CICIDS_DIR``, else ~/data/cicids2017."""
    found = data_dir_from_env(env)
    return found[1] if found else FALLBACK_DATA_DIR

TRAIN_DAY = "Monday"
CONTAMINATIONS = (0.01, 0.05, 0.10)

# name -> (feature columns, log-scale byte/packet totals?)
FEATURE_SETS = {
    "old": (FEATURE_COLUMNS, False),
    "new": (ALL_FEATURE_COLUMNS, True),
}


def select_features(minutes: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}; "
                         f"choose from {sorted(FEATURE_SETS)}")
    columns, use_log = FEATURE_SETS[feature_set]
    X = minutes[list(columns)]
    return log_scale(X) if use_log else X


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
                     contaminations=CONTAMINATIONS,
                     feature_set: str = "old") -> dict:
    """Train on Monday rows, score the other days. Returns per-detector metrics."""
    train = minutes[minutes["day"] == TRAIN_DAY]
    test = minutes[minutes["day"] != TRAIN_DAY]
    if train.empty or test.empty:
        raise ValueError("need Monday rows to train and other days to test")
    if train["is_attack"].any():
        raise ValueError("Monday training data contains attack minutes")
    X_train = select_features(train, feature_set)
    X_test = select_features(test, feature_set)
    y = test["is_attack"].to_numpy()
    types = sorted(t for t in test["attack_type"].unique() if t != BENIGN)

    results = {}
    for name, det in build_detectors(z_threshold, contaminations).items():
        det.train(X_train)
        pred = det.predict(X_test)
        p, r, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0)
        results[name] = {
            "scores": det.score(X_test),
            "pred": pred,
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
        "feature_set": feature_set,
        "y": y, "attack_type": test["attack_type"].to_numpy(),
        "index": test.index,
    }
    return results


# Port scan by 192.168.10.8, labeled BENIGN in the dataset (minutes, inclusive).
SUSPECT_WINDOW = ("2017-07-06 15:05", "2017-07-06 15:40")


def alarms_in_window(by_set: dict, start=SUSPECT_WINDOW[0],
                     end=SUSPECT_WINDOW[1]) -> dict:
    """Benign test minutes in ``[start, end]`` (whole minutes, inclusive) and,
    per feature set and detector, how many of its false alarms fall there."""
    start = pd.Timestamp(start).floor("min")
    end = pd.Timestamp(end).floor("min")
    out = {"_start": start, "_end": end}
    for fs, results in by_set.items():
        meta = results["_meta"]
        idx, y = meta["index"], meta["y"]
        inside = np.asarray((idx >= start) & (idx <= end))
        out["_benign_minutes"] = int((inside & (y == 0)).sum())
        out[fs] = {
            name: int(((r["pred"] == 1) & (y == 0) & inside).sum())
            for name, r in results.items() if name != "_meta"
        }
    return out


def print_alarms_in_window(win: dict) -> None:
    sets = [k for k in win if not k.startswith("_")]
    names = list(win[sets[0]])
    print(f"\nsuspect window {win['_start']:%a %H:%M} -> {win['_end']:%H:%M}: "
          f"{win['_benign_minutes']} minutes labeled benign")
    print("false alarms that fall in it (likely real detections):")
    header = f"{'detector':<16}" + "".join(f"{fs:>8}" for fs in sets)
    print(header)
    print("-" * len(header))
    for n in names:
        print(f"{n:<16}" + "".join(f"{win[fs][n]:>8d}" for fs in sets))


BASELINE = ("old", "zscore_robust")  # default alarm budget comes from here


def flag_with_alarm_budget(scores: np.ndarray, y: np.ndarray,
                           budget: int) -> np.ndarray:
    """Flag the highest-scoring minutes, raising at most ``budget`` false
    alarms: the threshold sits just below the (budget+1)-th highest benign
    score. Ties at that score are not flagged, so there may be fewer."""
    scores, y = np.asarray(scores, float), np.asarray(y)
    benign = np.sort(scores[y == 0])[::-1]
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if budget >= len(benign):
        return np.ones(len(scores), int)
    return (scores > benign[budget]).astype(int)


def equal_alarm_comparison(by_set: dict, budget: int | None = None) -> dict:
    """Recall (overall and per attack type) of every detector when each is
    allowed exactly ``budget`` false alarms. ``budget=None`` uses the false
    alarms of robust Z on the old features."""
    if budget is None:
        fs, det = BASELINE if BASELINE[0] in by_set else (next(iter(by_set)), BASELINE[1])
        budget = by_set[fs][det]["false_alarms"]
    out = {"_budget": int(budget)}
    for fs, results in by_set.items():
        meta = results["_meta"]
        y, types = meta["y"], meta["attack_type"]
        out[fs] = {}
        for name, r in results.items():
            if name == "_meta":
                continue
            pred = flag_with_alarm_budget(r["scores"], y, budget)
            out[fs][name] = {
                "recall": float(pred[y == 1].mean()) if y.any() else 0.0,
                "false_alarms": int(((pred == 1) & (y == 0)).sum()),
                "recall_by_type": {t: float(pred[types == t].mean())
                                   for t in r["recall_by_type"]},
            }
    return out


def print_equal_alarms(eq: dict) -> None:
    sets = [k for k in eq if k != "_budget"]
    names = list(eq[sets[0]])
    arrow = " -> ".join(sets)
    print(f"\nequal-false-alarm check: every detector allowed "
          f"{eq['_budget']} false alarms")
    print("(threshold picked with the test labels; for comparing, not deploying)")
    header = f"{'detector':<16}" + "".join(f"{'recall ' + fs:>14}" for fs in sets)
    print(header)
    print("-" * len(header))
    for n in names:
        print(f"{n:<16}" + "".join(f"{eq[fs][n]['recall']:>14.3f}" for fs in sets))

    print(f"\nrecall per attack type at equal false alarms ({arrow}):")
    types = list(eq[sets[0]][names[0]]["recall_by_type"])
    width = max(len(t) for t in types) + 2
    cell = 16
    header = f"{'attack type':<{width}}" + "".join(f"{n:>{cell}}" for n in names)
    print(header)
    print("-" * len(header))
    for t in types:
        row = f"{t:<{width}}"
        for n in names:
            vals = "->".join(f"{eq[fs][n]['recall_by_type'][t]:.2f}" for fs in sets)
            row += f"{vals:>{cell}}"
        print(row)


def compare_feature_sets(minutes: pd.DataFrame, z_threshold: float = 3.0,
                         contaminations=CONTAMINATIONS,
                         feature_sets=("old", "new")) -> dict:
    """Run :func:`evaluate_minutes` once per feature set."""
    return {fs: evaluate_minutes(minutes, z_threshold, contaminations, fs)
            for fs in feature_sets}


def print_comparison(by_set: dict) -> None:
    """Old vs new side by side: overall metrics, then recall per attack type."""
    sets = list(by_set)
    first = by_set[sets[0]]
    meta = first["_meta"]
    names = [k for k in first if k != "_meta"]
    print(f"\ntrain: Monday, {meta['n_train']} minutes (all benign)")
    print(f"test:  Tue-Fri, {meta['n_test']} minutes "
          f"({meta['n_attack_test']} attack, {meta['n_benign_test']} benign)")
    for fs in sets:
        cols, use_log = FEATURE_SETS[fs]
        print(f"  {fs}: {len(cols)} features"
              f"{', bytes/packets log-scaled' if use_log else ''}")

    cell = 30
    header = f"{'detector':<16}" + "".join(f"{fs:^{cell}}" for fs in sets)
    sub = f"{'':<16}" + f"{'prec':>7}{'recall':>7}{'f1':>7}{'alarms':>9}" * len(sets)
    print("\nalarms = false alarms (benign minutes flagged)")
    print(header + "\n" + sub)
    print("-" * len(sub))
    for n in names:
        row = f"{n:<16}"
        for fs in sets:
            r = by_set[fs][n]
            row += (f"{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}"
                    f"{r['false_alarms']:>9d}")
        print(row)

    arrow = " -> ".join(sets)
    print(f"\nrecall per attack type ({arrow}):")
    types = list(first[names[0]]["recall_by_type"])
    width = max(len(t) for t in types) + 2
    cell = 16
    header = f"{'attack type':<{width}}{'min':>5}" + "".join(f"{n:>{cell}}" for n in names)
    print(header)
    print("-" * len(header))
    for t in types:
        row = f"{t:<{width}}{meta['minutes_by_type'][t]:>5}"
        for n in names:
            vals = "->".join(f"{by_set[fs][n]['recall_by_type'][t]:.2f}" for fs in sets)
            row += f"{vals:>{cell}}"
        print(row)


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
        minutes = pd.read_pickle(Path(cache).expanduser())
        if set(ALL_FEATURE_COLUMNS) <= set(minutes.columns):
            if verbose:
                print(f"using cached minutes from {cache}")
            return minutes
        if verbose:
            print(f"cache {cache} is missing newer features; rebuilding it")
    minutes = aggregate_minutes(load_all(data_dir, verbose=verbose))
    if cache:
        minutes.to_pickle(Path(cache).expanduser())
    return minutes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=default_data_dir(),
                        help="folder with the CIC-IDS2017 CSVs (default: "
                             "$CICIDS_PATH, else $CICIDS_DIR, else "
                             f"{FALLBACK_DATA_DIR})")
    parser.add_argument("--cache", default=None,
                        help="optional pickle path for the per-minute table "
                             "(keep it outside the repo)")
    parser.add_argument("--z-threshold", type=float, default=3.0)
    parser.add_argument("--contamination", type=float, nargs="+",
                        default=list(CONTAMINATIONS))
    parser.add_argument("--features", choices=[*FEATURE_SETS, "both"],
                        default="both",
                        help="feature set to evaluate (default: old and new "
                             "side by side)")
    parser.add_argument("--alarm-budget", type=int, default=None,
                        help="false alarms allowed per detector in the "
                             "equal-false-alarm check (default: as many as "
                             "robust Z on the old features)")
    parser.add_argument("--no-equal-alarms", action="store_true",
                        help="skip the equal-false-alarm check")
    parser.add_argument("--suspect-window", nargs=2, metavar=("START", "END"),
                        default=list(SUSPECT_WINDOW),
                        help="count false alarms inside this window (default: "
                             "the Thursday 15:05-15:40 port scan)")
    parser.add_argument("--inspect-window", nargs=2, metavar=("START", "END"),
                        help="instead of evaluating, summarize one source's "
                             "flows in this window (minutes, inclusive)")
    parser.add_argument("--source", default=None,
                        help="source IP for --inspect-window (default: the "
                             "one with the most unique destination ports)")
    args = parser.parse_args()

    if args.inspect_window:
        flows = load_all(args.data_dir, verbose=False)
        print_window(inspect_window(flows, *args.inspect_window, args.source))
        return

    minutes = load_minutes(args.data_dir, args.cache)
    if args.features == "both":
        by_set = compare_feature_sets(minutes, args.z_threshold,
                                      args.contamination)
        print_comparison(by_set)
    else:
        results = evaluate_minutes(minutes, args.z_threshold,
                                   args.contamination, args.features)
        print_report(results)
        by_set = {args.features: results}
    print_alarms_in_window(alarms_in_window(by_set, *args.suspect_window))
    if not args.no_equal_alarms:
        print_equal_alarms(equal_alarm_comparison(by_set, args.alarm_budget))


if __name__ == "__main__":
    main()
