# Net Anomaly Dashboard

Detect anomalies in network telemetry — and **prove** the detector works.

This project generates realistic, *labeled* synthetic network telemetry
(latency, packet loss, throughput, error rate), compares an Isolation Forest
detector against a statistical Z-score baseline with real precision/recall/F1
numbers, serves detections over a FastAPI API, and visualizes everything in a
Streamlit dashboard with a live-stream replay mode.

## Problem

Network operations teams drown in metrics. A link degrades slowly over two
hours, or latency spikes for 60 seconds at 3 AM — per-metric static thresholds
either miss the slow failures or page engineers for noise. This project asks:
can a multivariate model catch what univariate thresholds miss, and can we
*measure* the difference instead of hand-waving about it?

## Architecture

```
┌──────────────┐     CSV      ┌──────────────┐    train/predict   ┌───────────┐
│  telemetry/  │ ──────────► │   detector/  │ ◄───────────────── │    api/   │
│  generator   │  labeled    │ IF + Z-score │                    │  FastAPI  │
│  (seeded)    │  1-min      │ evaluate.py  │                    │ /detect   │
└──────────────┘  samples    └──────┬───────┘                    └───────────┘
                                    │ scores
                                    ▼
                             ┌──────────────┐
                             │  dashboard/  │
                             │  Streamlit + │
                             │  Plotly      │
                             └──────────────┘
```

Data flows one way: the generator produces labeled telemetry → detectors train
on the past and score the present → the API serves scores → the dashboard
visualizes them. The API and dashboard share the same detector code, so what
you see in the UI is exactly what the API returns.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate 72h of labeled telemetry (deterministic: same seed, same data)
python -m telemetry.generate --hours 72 --anomalies 12 --out data/telemetry.csv

# 2. Train + compare detectors (prints the precision/recall/F1 report)
python -m detector.evaluate --hours 168 --anomalies 30 --seed 7

# 2b. Compare every setup (raw vs daily pattern removed vs robust Z), 20 seeds
python -m detector.evaluate --compare --seeds 20

# 3. Serve detections
uvicorn api.app:app --port 8000
# POST /detect with {"points": [...], "detector": "isolation_forest"}

# 4. Open the dashboard
streamlit run dashboard/app.py
```

## How detection works

Both detectors train **unsupervised** on the first 70% of the series
(chronological split — in production you only ever train on the past) and are
evaluated on the last 30% against the injected labels.

- **Isolation Forest** (primary): an ensemble that isolates observations by
  random partitioning. Points with short average isolation path lengths are
  anomalous. It models the *joint* distribution across all four metrics, so a
  subtle simultaneous drift in latency + loss + throughput looks anomalous even
  when no single metric crosses a threshold.
- **Z-score** (baseline): flags a point when any single metric deviates more
  than 3σ from its training mean. Simple, explainable — and blind to
  cross-metric patterns.

## Measured results

`python -m detector.evaluate --hours 168 --anomalies 30 --seed 7`
(70/30 chronological split, IF contamination=0.08, Z threshold=3.0):

| detector         | precision | recall | F1    |
|------------------|-----------|--------|-------|
| isolation_forest | 1.000     | 0.564  | 0.722 |
| zscore           | 1.000     | 0.388  | 0.559 |

Recall broken down by anomaly type — this is where the story lives:

| detector         | spike | shift | drift |
|------------------|-------|-------|-------|
| isolation_forest | 1.00  | 1.00  | 0.36  |
| zscore           | 1.00  | 0.99  | 0.11  |

Both detectors nail spikes and sustained shifts. The Z-score baseline goes
nearly blind on **gradual drift** (recall 0.11): a slow ramp never deviates far
enough on any single metric at any single moment. Isolation Forest catches 3×
more of it (0.36) because the *combination* of small deviations across metrics
is unusual in the joint distribution. Neither is perfect on drift — the early
ramp genuinely looks normal, which is also true in production.

## Update: a fairer baseline

After I posted the results above, a friend pointed out that the Z-score was set
up to lose. Two things were wrong with it:

1. **The daily pattern.** Throughput swings by about 440 Mbps over a day. Z-score
   treats that whole range as normal, so a slow drift hides inside it. Fix:
   learn the typical value for each hour of the day from the training window
   and subtract it (`detector/preprocess.py`).
2. **Anomalies in the training data.** The injected spikes, shifts and drifts
   in the first 70% blow up the standard deviation, so the 3σ line ends up far
   too high. Fix: a robust Z-score that uses the median and MAD (median
   absolute deviation) instead of the mean and std.

`python -m detector.evaluate --compare --seeds 20` (averaged over 20 simulated
weeks, same settings as above):

| setup                 | detector         | F1    | drift recall | false alarms |
|-----------------------|------------------|-------|--------------|--------------|
| raw data              | isolation_forest | 0.721 | 0.41         | 0.0          |
| raw data              | zscore           | 0.490 | 0.17         | 0.0          |
| daily pattern removed | isolation_forest | 0.754 | 0.46         | 0.6          |
| daily pattern removed | zscore           | 0.602 | 0.24         | 0.0          |
| robust Z-score        | zscore           | 0.818 | 0.58         | 0.1          |
| both fixes            | isolation_forest | 0.754 | 0.46         | 0.6          |
| both fixes            | zscore           | 0.913 | 0.79         | 5.5          |

So on raw data with default settings, Isolation Forest beats the textbook
Z-score. With both fixes, the simple Z-score beats Isolation Forest clearly,
and it kept winning when I also tuned Isolation Forest's contamination on a
validation window. How the data was prepared mattered more than which method
was used.

Part of this is the synthetic data itself: every injected drift pushes each
metric clearly in one direction, which is exactly what a per-metric check is
good at. Isolation Forest's strength (odd combinations of metrics that are each
normal on their own) never really gets tested here. Real traffic is the next
step.

Both fixes are toggles in the dashboard sidebar ("Remove daily pattern",
"Robust Z-score") and flags on the evaluation script (`--deseason`,
`--robust-z`). Defaults are unchanged, so the original numbers above still
reproduce.

## Real data (CIC-IDS2017)

Synthetic data only goes so far, so I ran the same detectors on CIC-IDS2017
(the labeled flow CSVs; the data is not in the repo).

```bash
export CICIDS_PATH=/path/to/TrafficLabelling   # folder with the CSVs
python -m realdata.evaluate --cache /tmp/cicids_minutes.pkl
```

`--data-dir` overrides `CICIDS_PATH`. The older name `CICIDS_DIR` still works
as a fallback; without either, the default is `~/data/cicids2017`.

**Setup.** Flows are grouped into 1-minute rows. Train on Monday (all benign,
487 minutes), test on Tuesday-Friday (1,967 minutes, 520 with an attack). A
minute counts as an attack if any flow in it is labeled as one.

- **Old features (7):** minute totals: flows, bytes, packets, unique source
  IPs, unique destination ports, mean flow duration, SYN flags.
- **New features (11):** the old ones plus the busiest single source in the
  minute: its flow count, unique destination ports, unique destination IPs,
  and failed/short flows (no payload, or at most 2 packets). Bytes and packets
  are log-scaled. The idea: one noisy machine stands out even when the minute
  totals don't move.

**Results at each detector's default threshold** (alarms = benign minutes
flagged):

| detector      | F1 old | F1 new | recall old | recall new | alarms old | alarms new |
|---------------|--------|--------|------------|------------|------------|------------|
| raw Z         | 0.300  | 0.331  | 0.202      | 0.242      | 76         | 115        |
| robust Z      | 0.357  | 0.431  | 0.277      | 0.435      | 143        | 303        |
| IF (c=0.01)   | 0.148  | 0.246  | 0.081      | 0.152      | 6          | 44         |
| IF (c=0.05)   | 0.280  | 0.322  | 0.185      | 0.229      | 70         | 101        |
| IF (c=0.10)   | 0.369  | 0.361  | 0.294      | 0.290      | 156        | 166        |

**Equal-false-alarm check.** The new features raise recall, but they also
raise false alarms, so part of the gain is just flagging more. To separate
the two, every detector's threshold is moved until it raises the same 143
false alarms (robust Z on the old features). The threshold is picked with the
test labels, so this is for comparing, not a setting you could deploy.

| detector | recall old | recall new |
|----------|------------|------------|
| raw Z    | 0.263      | 0.269      |
| robust Z | 0.283      | 0.296      |
| IF       | 0.288      | 0.287      |

(The three IF settings give the same row: contamination only sets the
threshold, and this check sets the threshold itself.)

At the same alarm budget the new features help only a little.

**Robust Z recall per attack type** (share of that type's minutes flagged):

| attack type         | minutes | default old | default new | equal alarms old | equal alarms new |
|---------------------|---------|-------------|-------------|------------------|------------------|
| Bot                 | 163     | 0.10        | 0.29        | 0.10             | 0.17             |
| DDoS                | 21      | 0.95        | 1.00        | 0.95             | 1.00             |
| DoS GoldenEye       | 8       | 0.38        | 0.75        | 0.38             | 0.50             |
| DoS Hulk            | 21      | 0.90        | 0.86        | 0.90             | 0.86             |
| DoS Slowhttptest    | 19      | 0.26        | 0.42        | 0.26             | 0.37             |
| DoS slowloris       | 27      | 0.48        | 0.52        | 0.48             | 0.30             |
| FTP-Patator         | 64      | 0.34        | 0.39        | 0.36             | 0.30             |
| Heartbleed          | 11      | 0.55        | 0.45        | 0.55             | 0.45             |
| Infiltration        | 28      | 0.64        | 0.71        | 0.64             | 0.68             |
| PortScan            | 27      | 0.41        | 0.44        | 0.41             | 0.44             |
| SSH-Patator         | 63      | 0.06        | 0.16        | 0.08             | 0.08             |
| Web Brute Force     | 44      | 0.14        | 0.55        | 0.14             | 0.16             |
| Web SQL Injection   | 3       | 0.00        | 0.00        | 0.00             | 0.00             |
| Web XSS             | 21      | 0.05        | 0.76        | 0.05             | 0.10             |

What I take from this:

- The big jumps for web attacks (XSS 0.05 -> 0.76, Brute Force 0.14 -> 0.55)
  mostly disappear at equal false alarms (0.10 and 0.16).
- In those minutes the "busiest source" is the web server (192.168.10.50)
  answering the attacker on many ports, not the attacker. CICFlowMeter
  sometimes records a connection from the server's side. It is still a real
  signal, just not the one I expected.
- Log-scaling on its own made robust Z slightly worse (F1 0.357 -> 0.320 with
  the old features): quiet minutes start to look unusual on the low side.
- Bot and SSH-Patator stay mostly missed. At one-minute granularity they
  don't stand out enough.

**A labeling problem: Thursday 15:05-15:40.** In that window 192.168.10.8 runs
a port scan: 59,047 flows, about 1,000 different destination ports every
minute, 304 internal destination IPs. **59,033 of those flows (99.98%) are
labeled BENIGN**; only 14 are labeled Infiltration. This looks like the second
stage of the infiltration attack (the compromised machine scanning the
network), left unlabeled. 22 minutes in the window count as benign, and most
detectors raise 17-19 of their "false alarms" there, so their real precision
is somewhat better than the tables show. The evaluation prints these counts
(the "suspect window" table). To reproduce the flow-level check:

```bash
python -m realdata.evaluate --inspect-window "2017-07-06 15:05" "2017-07-06 15:40" \
    --source 192.168.10.8
```

**In the dashboard.** Set "Data source" to CIC-IDS2017 in the sidebar. The
data folder comes from the sidebar text box, else `CICIDS_PATH` (or
`CICIDS_DIR`):

```bash
CICIDS_PATH=/path/to/TrafficLabelling streamlit run dashboard/app.py
```

Pick a day (Tuesday-Friday), detector and feature set. The chart shows each
per-minute feature with flagged minutes in red and labeled attack minutes
shaded by type. On Thursday the suspect window is outlined in orange. Above
the chart are precision, recall, F1 and false alarms for that day, and below
it recall per attack type. The first load takes about a minute; after that,
switching settings is instant.

## Key design decisions

1. **Measure, then pick the detector.** The first version picked Isolation
   Forest because it beat a raw Z-score (F1 0.722 vs 0.559). The fairer
   comparison in the update above flipped that. Keeping both detectors behind
   the same interface is what made re-running the comparison cheap.

2. **Labeled synthetic data instead of "looks right" evaluation.** Anomaly
   detection is usually evaluated by eyeballing charts, which proves nothing.
   Injecting labeled anomalies (spike / shift / drift) turns it into a
   supervised benchmark: precision, recall, F1, and per-type recall. The labels
   are the reason the comparison above is a measurement, not an opinion.

3. **Seeded, deterministic generation.** Same seed → byte-identical dataset, on
   any machine. That makes the evaluation reproducible, the tests meaningful
   (determinism is asserted in `tests/test_generator.py`), and the API's
   startup training reproducible.

4. **Chronological train/test split.** No shuffling. Shuffling time series
   leaks the future into training and inflates scores — the 70/30 split mirrors
   how the model would actually be deployed.

5. **Small API surface.** Two endpoints (`/health`, `/detect`), strict pydantic
   validation, batch input. A detection service should be boring and correct.

## Project structure

```
telemetry/      Synthetic generator: diurnal patterns + noise, labeled
                spike/shift/drift injection, CLI (python -m telemetry.generate)
detector/       IsolationForestDetector + ZScoreDetector (train/predict/score,
                joblib save/load), evaluate.py comparison report
api/            FastAPI service: POST /detect (batch, validated), GET /health
dashboard/      Streamlit app: Plotly charts, alert table, metric cards,
                live-stream replay mode
realdata/       CIC-IDS2017 loader, per-minute features (totals + busiest
                source), evaluate.py old vs new feature comparison
tests/          pytest: generator determinism, detector F1, API contract
.github/        CI: install + pytest on 3.11/3.12, push and PR
data/           Generated CSVs (gitignored)
models/         Saved detectors (gitignored)
```

## Demo it in 2 minutes

1. `streamlit run dashboard/app.py` → sidebar: 72 hours, 12 anomalies, seed 42.
2. Point at the red X markers on the latency chart — those are detections, and
   the F1 card shows the score against ground-truth labels.
3. Flip the detector to `zscore` and watch drift anomalies disappear from the
   chart while spikes stay — the core finding, live.
4. Tick **"Simulate live stream"** → Replay: the last 4 hours replay as a live
   feed with alerts firing.
5. `curl -X POST localhost:8000/detect` with a spiky point (see API section
   above) → `"is_anomaly": true`.

## Tech

Python 3.11+ · scikit-learn (Isolation Forest) · FastAPI + pydantic · Streamlit
+ Plotly · pandas/numpy · pytest · GitHub Actions. No API keys, no external
services — everything runs locally.
