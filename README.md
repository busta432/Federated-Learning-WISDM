# Personalised Federated Learning for Wearable Activity Recognition

Activity recognition (18-class classification) from smartwatch accelerometer and
gyroscope data (WISDM dataset). The project builds centralised baselines,
simulates federated averaging (FedAvg) across participants, and studies whether
fine-tuning on a small labelled support set helps an unseen participant.

This is a single-machine simulation. It does not provide formal privacy
guarantees, clinical claims, or a multi-device deployment.

For a full recap of every week, the key numbers and the ideas behind them, see
[`Project-Summary.md`](Project-Summary.md).

## Research questions

- How do centralised training and federated averaging compare on the same
  held-out participants and evaluation windows? *(Week 5)*
- Does supervised fine-tuning on a small support set improve a global model on
  separate query windows from an unseen participant? *(Week 6)*
- Minor: heterogeneity across participants *(Week 5)*. Phone vs watch fusion was
  ruled out in Week 2 because the two devices share no verifiable clock.

## Dataset

[WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)
(51 participants, 18 activities, phone and watch accelerometer and gyroscope,
nominally 20 Hz). The raw data is not included in this repository. Download and
extract it, then point `RAW_DIRECTORY` in `NCP-WISDM.ipynb` at
`wisdm-dataset/raw/`. See `WISDM-dataset-description.pdf` for the official
description.

All modelling uses the **watch** accelerometer + gyroscope: 10 s
non-overlapping windows with 30 features (mean, population std, min, max and
RMS per axis and sensor). Participants are split **by person** (seed 42):
31 train / 10 validation / 10 test.

## Notebooks (run in this order)

| Week | Notebook | What it does | Outputs |
|---|---|---|---|
| 1-2 | `NCP-WISDM.ipynb` | Parsing, data audit, segmentation, cleaning, accel/gyro pairing, windowing, features, participant split | repository root |
| 3 | `NCP-WISDM-Baselines.ipynb` | Training-only scaler, majority / logistic regression / MLP baselines, learning-rate grid search, error analysis | `WISDM_baseline_outputs/` |
| 4 | `NCP-WISDM-FedAvg.ipynb` | FedAvg implementation, aggregation and independence checks, 10-round prototype, runtime budget | `WISDM_fedavg_outputs/` |
| 5 | `NCP-WISDM-Comparison.ipynb` | FedAvg candidate selection, freeze, test comparison of all methods, client heterogeneity, controlled client reassignment | `WISDM_week5_outputs/` |
| 6 | `NCP-WISDM-Personalisation.ipynb` | Temporal support/query split, independent per-user fine-tuning of the global FedAvg model, validation search, frozen test evaluation | `WISDM_week6_outputs/` |

Each notebook reads the frozen outputs of the earlier weeks and checks that
they are consistent before doing anything new (for example, Week 5 refuses to
run if the Week 3 checkpoint is not the grid-search winner).

## Results so far

**Week 3 - validation users** (central models)

| Model | Validation Macro F1 |
|---|---|
| Majority class | 0.006 |
| Logistic regression | 0.662 |
| MLP 30-128-18, lr 0.075 (grid of 12 learning rates) | 0.724 |

**Week 5 - frozen test users** (10 users, 3,049 windows; chosen on validation, scored once)

| Run | Test Macro F1 | Mean per-user Macro F1 | Training updates |
|---|---|---|---|
| Logistic regression | 0.659 | 0.639 | 171 lbfgs iterations |
| Central MLP | **0.683** | **0.661** | 5,694 SGD steps |
| FedAvg, 3 local epochs, round 98 of 100 | 0.510 | 0.495 | 14,700 client SGD steps |
| FedAvg, same recipe, randomly reassigned clients | 0.509 | 0.494 | 14,250 client SGD steps |

FedAvg was still improving at the 100-round cap and used the protocol learning
rate (0.01) rather than a tuned one. Reassigning windows to artificial clients
removed almost all feature heterogeneity between clients but did not change the
FedAvg result. Label skew between real participants is small (median TV
distance 0.011).

**Week 6 - personalisation** (per-user query Macro F1; not comparable with the
whole-test Week 5 scores): each validation/test recording is split in time; the
first 20 % is labelled support (52-54 windows, about 9 minutes per user, all 18
activities) and the rest is query, with boundary-crossing windows purged. The
adaptation setting was chosen on validation users (lr 0.01, 3 epochs = 3 SGD
steps) and frozen before any test query was scored.

| Split | Mean query Macro F1 before -> after | Mean user change | Better / worse / unchanged |
|---|---|---|---|
| Test (10 users) | 0.497 -> 0.507 | +0.010 | 9 / 1 / 0 |
| Validation (10 users, chose the setting) | 0.545 -> 0.554 | +0.008 | 6 / 2 / 2 |

Personalisation helped almost every user, but by a small amount: a few SGD
steps nudge the weak global FedAvg model rather than transform it.

## Repository layout

| Path | Description |
|---|---|
| `NCP-WISDM*.ipynb` | The five notebooks above |
| `Project-Summary.md` | Week-by-week recap, key numbers and concepts |
| `Project-Scope.odt` | Project scope document |
| `conflict_log.csv` | Duplicate timestamps with conflicting values inside a segment (header only if none) |
| `Label_Conflict_Log.csv` | Rows sharing a file and timestamp but labelled with different activities |
| `exclusions.csv` | Every excluded row, segment or unpaired segment, with a level and reason |
| `exclusions_by_user_class.csv` | Accepted/rejected windows and excluded rows per user and activity (chosen feature mode) |
| `window_manifest.csv` | Every candidate watch window of the chosen mode: validity, status, rejection reason, raw-source lines |
| `window_residual.csv` | Accel/gyro start/end residuals for every paired window |
| `user_eligibility.csv` | Usable windows and missing classes per user, checked before the split is frozen |
| `split_manifest.csv` | Frozen participant split (user, split, seed) |
| `frozen_rules.json` | Frozen window, validity, pairing and split settings |
| `alignment_audit.md` | Accel/gyro and phone/watch clock evidence, tolerances, rejection counts and decisions |
| `cross_device_audit.csv` | Phone vs watch span offsets per (subject, activity) |
| `features_watch.parquet`, `feature_columns.csv` | Watch feature table with trace columns, and the explicit feature-column list |
| `WISDM_baseline_outputs/` | Week 3: scaler, label map, initial MLP weights, central models, grid search, validation predictions, error analysis |
| `WISDM_fedavg_outputs/` | Week 4: aggregation/independence check logs, prototype history and checkpoints, learning curve, runtime budget |
| `WISDM_week5_outputs/` | Week 5: frozen configuration, test manifest, run configurations, test predictions, `main_results.csv`, heterogeneity plots, reassignment manifest, interpretation |
| `WISDM_week6_outputs/` | Week 6: support/query manifest and checks, adaptation checks, validation search, frozen protocol, query predictions, adapted checkpoints per user, per-user results and change plot, interpretation |

## Pipeline (Weeks 1-2)

1. **Parse** all 204 raw files into one table, validating every line (6 fields,
   integer subject/timestamp, finite x/y/z) and logging rejects to
   `parse_errors.csv`; cache it as `wisdm_raw.parquet` with each row's raw
   `Source_Line`.
2. **Audit**: coverage, missing files/activities, duplicates, clock resets,
   sampling rates, block lengths.
3. **Segment** each file at activity changes, clock resets (any backwards
   step) and long gaps (forward step over 0.5 s) before anything else.
   Separate occurrences of an activity are never concatenated.
4. **Clean** without sorting: resolve duplicate timestamps (keep first, log
   conflicts), remove rows whose timestamp is shared by two activities, drop
   exact-copy (replayed) segments, then assert time strictly increases inside
   every segment. Timestamps stay as integer nanoseconds; a local origin is
   subtracted before conversion to seconds.
5. **Pair accel/gyro segments by time overlap** (one-to-one, largest overlap
   first) inside each subject, device and activity, verify the clock
   relationship, and set a common origin per pair.
6. **Window** (10 s non-overlapping windows) and compute per-sensor validity
   statistics directly on retained samples (no interpolation). Rules:
   at least 160 samples per sensor, observed span of at least 8 s, no gap
   over 0.5 s. A separate accel-only fallback windows every watch accel
   segment on its own origin.
7. **Check eligibility, then split** by participant (60/20/20 = 31 train /
   10 eval / 10 test, seed 42). Rules are judged on training subjects only,
   then frozen.
8. **Pair windows** (start/end residuals within 0.25 s), choose the feature
   mode (watch accel+gyro if at least 95% of rule-valid training windows
   match, otherwise the 15-feature accel fallback) and extract features.
   The watch matched 100 %, so the mode is `watch_accel_gyro`.
9. **Audit the phone/watch clock**. Fusion is only allowed on shared-clock
   evidence; none was found, so fusion is not used.

## Methods (Weeks 3-6)

- **Week 3 - baselines.** `StandardScaler` fitted on training windows only and
  reused everywhere. One shared evaluator: pooled-window Macro F1 over all 18
  label IDs (`zero_division=0`), accuracy, per-class recall and, kept separate,
  the mean of per-user Macro F1. MLP 30-128-18 (ReLU, cross-entropy, SGD without
  momentum, batch 64, up to 50 epochs, best validation epoch). The initial MLP
  weights are saved once and reused by every later MLP and FedAvg run.
- **Week 4 - FedAvg.** One client per training participant; 10 clients sampled
  per round without replacement; each client trains a fresh copy of the global
  model; aggregation weights each selected client by its number of windows.
  Nine correctness checks (weighted average, one-client aggregate, client order,
  in-memory independence, zero learning rate) pass before any accuracy is read.
- **Week 5 - comparison.** Two FedAvg candidates (1 vs 3 local epochs, lr 0.01,
  100 rounds) selected on validation; configuration and test window manifest
  frozen with a SHA-256 fingerprint before scoring the test users once. Client
  heterogeneity measured (sizes, total-variation label skew, between/within
  feature variance), plus a controlled reassignment of the exact training
  windows into artificial clients of the original sizes.
- **Week 6 - personalisation.** Support = first 20 % of every recording by
  source time, query = the rest, boundary-crossing windows purged and verified
  with raw source line numbers. Every user is fine-tuned independently from the
  same Week 5 checkpoint using only their own support windows; candidate
  settings are chosen on validation users only, then frozen before test users
  are adapted and scored on their query windows.

## Data findings

- Subject 1629: every activity is recorded twice as an exact copy (72 segments
  dropped).
- Subject 1649 (watch): 1,160 accel and 1,159 gyro samples for activities M and O
  share identical timestamps and values. These rows are excluded from both
  activities (4,638 rows in total).
- Accel/gyro clocks overlap in time for 1,819 of 1,820 candidate pairs. The
  remaining pair (subject 1642, phone, activity J) is a mis-pairing.
- The phone gyroscope starts later than the accelerometer by a median of
  about 0.15 s (watch: 0.05 s).
- Sampling rates are not uniform (20 Hz for most files; some 25 Hz and 50 Hz).
- 7 training participants miss one or two activities; otherwise every
  participant recorded all 18 activities in almost equal amounts.
- Eating and drinking activities (H, I, J, K, L) account for about 43 % of the
  central MLP's validation errors: they share the same hand-to-mouth motion.

## Status

- [x] Data audit
- [x] Segmentation, duplicate resolution, common origin, windowing
- [x] Accel/gyro window pairing and residual audit
- [x] Saved user-disjoint splits and cross-device clock audit
- [x] Logistic regression and MLP baselines, learning-rate grid search
- [x] Federated averaging implementation and correctness checks
- [x] Frozen central vs federated comparison, heterogeneity analysis, client reassignment
- [x] Personalisation experiments (temporal support/query split, independent adaptation, validation search, test evaluation)

## Running

```bash
pip install pandas numpy polars scikit-learn matplotlib pyarrow
pip install torch --index-url https://download.pytorch.org/whl/cpu
jupyter notebook
```

Open the notebooks from the repository root (they find their inputs relative to
the current folder) and run them in the order of the table above, each with
**Kernel -> Restart & Run All**. All model training is single-threaded and
seeded (seed 42), so reruns reproduce the saved results exactly. Weeks 3-6 each
run in under about a minute on a laptop CPU.

The Week 1-2 notebook is the heavy one: the full table is about 0.75 GB per copy
in memory (15.6M rows), and the cleaning cells make several copies, so 8 GB of
RAM is tight. Restart the kernel and reload from the parquet cache if memory is
low. The validating parser peaks at about 2.2 GB and takes about a minute, so
only re-run it when the cache needs rebuilding.
