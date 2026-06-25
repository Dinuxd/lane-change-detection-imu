# Model Card

## Intended Use

Prototype abrupt lane-change detection from IMU data for a vehicle monitoring / FYP system.

This model should be treated as an alerting signal, not a final safety product.

## Model

- Selected model: `xgboost_summary`
- Frameworks: scikit-learn preprocessing + XGBoost classifier
- Input: 3.5-second IMU windows sampled at 20 Hz
- Window stride: 0.25 seconds
- Target: binary abrupt lane-change event, where `abs(event_class) > 0`
- Threshold: `0.011565`, selected for F2 on internal validation

Training data comes from Dinupa Devinda's public BYD/BMI160 IMU driving-events dataset:

- Zenodo record: https://zenodo.org/records/20807506
- DOI: https://doi.org/10.5281/zenodo.20807506
- Kaggle mirror: https://www.kaggle.com/datasets/dinupadevinda/byd-atto-bmi160-imu-driving-events

## Features

The model uses accelerometer and gyroscope channels plus derived features:

```text
acc_x, acc_y, acc_z
gyro_x, gyro_y, gyro_z
acc_mag, gyro_mag
sensor derivatives
jerk and gyro-difference magnitudes
roll/pitch estimates
filtered companion channels
```

Window-level summary statistics are passed to the XGBoost classifier.

## Metrics

Final internal validation:

```text
precision         0.5066
recall            0.9809
f1                0.6681
f2                0.8262
balanced accuracy 0.8479
PR-AUC            0.8722
ROC-AUC           0.9497
```

The threshold intentionally favors recall. That is useful when missing a lane-change event is worse than producing extra candidate alerts, but it also creates many false-positive windows.

## Risks And Limitations

- Not production-ready.
- False positives need further reduction before deployment.
- Performance may change with sensor placement, calibration, vehicle type, road surface, and speed.
- Evaluation is from a limited local dataset, so external validation is still needed.
- The model detects lane-change-like motion, not driver intention or lane-line position.

## Recommended Next Steps

- Collect more normal driving under varied road conditions.
- Add live Raspberry Pi testing with fixed IMU mounting.
- Tune threshold for deployment tradeoffs.
- Add event-level smoothing or voting to reduce window-level false alarms.
