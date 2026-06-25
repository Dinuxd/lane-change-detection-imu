# Lane Change Detection from IMU Signals

Recall-focused machine learning prototype for detecting abrupt lane-change events from vehicle IMU data.

The final selected model is an XGBoost classifier trained on summary features extracted from 3.5-second windows of accelerometer and gyroscope signals. It is designed as an alerting prototype: high recall is prioritized, so false-positive windows are expected.

## Repository Layout

- `src/lane_change_detector.py` - runnable inference script for CSV files.
- `models/best_lane_change_detector.joblib` - final XGBoost model bundle.
- `models/best_lane_change_metadata.json` - model metadata, features, threshold, and metrics.
- `notebooks/lane_change_detection_pipeline.ipynb` - cleaned training/evaluation notebook.
- `notebooks/legacy_tcn_experiment.ipynb` - earlier TCN experiment notebook.
- `notebooks/lane_change_visualization.ipynb` - exploratory visualization notebook.
- `reports/figures/` - selected evaluation figures from the training pipeline.
- `samples/` - small CSV samples for testing inference.
- `DATASET.md` - dataset notes and limitations.
- `MODEL_CARD.md` - intended use, metrics, and risk notes.

The full dataset was created/collected by Dinupa Devinda for the Vehicular Black Box FYP and is published separately:

- Zenodo: [BYD Vehicle BMI160 IMU Dataset for Harsh Braking and Lane Change Events on Sri Lankan Urban Roads](https://zenodo.org/records/20807506)
- DOI: [10.5281/zenodo.20807506](https://doi.org/10.5281/zenodo.20807506)
- Kaggle mirror: [BYD Atto BMI160 IMU Driving Events](https://www.kaggle.com/datasets/dinupadevinda/byd-atto-bmi160-imu-driving-events)

Raw full CSV datasets are not duplicated in this repository.

## Method Summary

```text
raw IMU CSV
-> timestamp parsing and run-level grouping
-> resample to 20 Hz
-> derive motion features
-> build 3.5-second sliding windows
-> compute summary statistics per window
-> XGBoost classifier
-> F2-selected decision threshold
-> lane-change / normal decision
```

Core raw sensor inputs:

```text
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
```

Derived features include acceleration magnitude, gyroscope magnitude, sensor derivatives, jerk magnitude, estimated roll/pitch, and filtered companion channels.

## Results Snapshot

Final internal validation at threshold `0.011565`:

```text
precision              0.5066
recall                 0.9809
f1                     0.6681
f2                     0.8262
balanced_accuracy      0.8479
pr_auc                 0.8722
roc_auc                0.9497
false_positive_windows_per_minute 21.93
```

This means the detector catches most lane-change windows, but it also fires often. It should be described as a recall-focused prototype, not production-ready.

## Run Inference

Install dependencies:

```bash
pip install -r requirements.txt
```

Run on a sample lane-change event:

```bash
python src/lane_change_detector.py --csv samples/sample_lane_change_event.csv --out predictions.csv
```

Run on a normal-driving sample:

```bash
python src/lane_change_detector.py --csv samples/sample_normal_drive.csv --out normal_predictions.csv
```

Expected input columns:

```text
timestamp, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
```

Optional columns such as `event_class`, `source_file`, `road_type`, and `harsh_event` are accepted when available.

## Important Note

This project is useful as a research/FYP prototype and portfolio project. Before real vehicle deployment, it needs more diverse road data, calibration across different sensor mountings, false-positive reduction, and live Raspberry Pi validation.
