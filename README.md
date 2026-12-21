# Gated reconstruction for spacecraft telemetry

This branch contains the PyTorch implementation, experiment controls, score replay and paired visualisation scripts. Supply your own data and keep run directories outside the source tree.

## Setup

Use Python 3.10–3.12 and run commands from the repository root. The Python tests use synthetic inputs. They do not download datasets or fit a detector.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

If you use an existing CUDA environment, keep the matching PyTorch build. The training command selects CUDA when available. Use `--device cpu` for CPU only.

## SMAP and MSL

Use the per-entity arrays and inclusive anomaly intervals distributed by [Telemanom](https://github.com/khundman/telemanom). Place the files under one root as shown below. Keep each series separate.

```text
../data/nasa/
    train/A-1.npy
    test/A-1.npy
    labeled_anomalies.csv
```

Each array has shape `[time, variables]`. The first column is the target telemetry signal. The shared MLP transforms each variable independently. Only the cross-variate attention controls mix variables. The entity lists in [data.py](telemetry/data.py) exclude the ambiguous P-2 identifier.

```sh
python -m telemetry.train --root ../data/nasa --dataset SMAP --entity A-1 --out ../runs/base --features
python -m telemetry.train --root ../data/nasa --dataset MSL --entity all --out ../runs/base --features
```

Use `--entity all` for a complete roster. The command reports entities that are too short for the requested split. Keep each protocol in its own output root.

| Protocol | Nominal training series | Threshold source |
| --- | --- | --- |
| `independent` (default) | Chronological training, validation and calibration segments | Reserved nominal calibration scores |
| `validation` | Training and validation segments | Same validation segment used to select the checkpoint |
| `offline` | Training and validation segments | Entire test score distribution, including anomalies |

The independent split reserves at least 110 validation rows and 300 calibration rows. Changing the split can change the fitted model. To compare cutoffs on identical scores, use the replay command below.

## Attitude recordings

For prepared data, point `--root` at the directory with `dataset_manifest.json`, `sessions/` and `cases/`. To prepare data from scratch, use 24 nominal GB18030 CSV recordings. Filenames must include `YYYY.MM.DD.HH.MM.SS`. Column 0 contains `DD:MM HH:MM:SS:fff`. Columns 5–10 (zero-based) must match `MEASUREMENT_NAMES` in [injection.py](telemetry/injection.py).

```sh
python -m telemetry.injection --source-dir ../data/nominal --output-dir ../data/attitude
python -m telemetry.train --root ../data/attitude --dataset ATTITUDE --entity all --out ../runs/base --features
```

Acquisition order assigns 14 training, 2 validation, 2 calibration and 6 test sessions. The generator preserves the clean test sessions and creates synthetic spikes, level shifts, drifts and stuck-at intervals. Each target from `target_0` to `target_5` moves to column 0 in turn. Standardisation uses training samples only. The causal EMA resets at session boundaries and uses a current-sample weight of 0.8 by default.

## Model controls and scoring

The Gateformer adaptation combines whole-window and temporal patch representations with two gates. The default `full_retrain` uses token-wise MLP refinement. Set `--variant` to compare one control at a time. See [the model registry](telemetry/models/__init__.py) for all configurations.

```sh
python -m telemetry.train --root ../data/nasa --dataset SMAP --entity A-1 --variant tail_inclusive --out ../runs/base
python -m telemetry.train --root ../data/nasa --dataset SMAP --entity A-1 --variant full_attention --out ../runs/base
```

The model minimises target reconstruction MSE on nominal windows of length 100 with stride 1. Validation MSE selects the checkpoint. Each sample receives the mean squared residual over overlapping windows. The shared evaluation support starts at zero-based index 100 in each session. An alarm fires when the score reaches or exceeds the selected quantile cutoff (`--q 0.995` by default). Overlapping reconstructions use future samples within a window.

A run writes checkpoints, loss history and per-case scores under `<out>/<variant>/<dataset>/<entity>/`. Repeat an unchanged command to resume. Choose a new output root when inputs, code or settings change.

## Replay thresholds without fitting

```sh
python -m telemetry.thresholds --root ../runs/base --out ../runs/replay
```

Replay reads saved `full_retrain` scores only. Available rules depend on the stored calibration scores. The native cutoff, full-test quantiles and past-only rule also work with offline runs. For existing NASA score caches use `--cache` with a directory containing `jobs/ni/<dataset>/<entity>/arrays.npz`.

The report contains case, event, entity and summary CSVs. Precision, recall, F1 and false-positive rate are fractions. Point adjustment credits an entire labelled interval when any eligible point in it triggers an alarm. Dataset summaries average entities equally. Attitude detection metrics use injected cases and nominal false-positive rates use clean cases.

## Optional paired t-SNE in R

The full model's `--features` option exports two 128-dimensional target vectors per test window, one before the first update and one at the selected checkpoint. A window receives a positive label if it contains any annotated anomaly. Install `data.table`, `ggplot2` and `Rtsne` in R.

```sh
Rscript scripts/paired_tsne.R ../runs/base/full_retrain MSL ../plots
```

The script samples matched windows across the entities present, fits the two projections independently and exports a PDF and coordinates. Check the reported coverage before interpreting a dataset view. Use the score metrics to assess detection performance.
