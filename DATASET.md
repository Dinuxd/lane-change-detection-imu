# Dataset Notes

## Source Data

The model was trained from the dataset created/collected by Dinupa Devinda for the final year project "Vehicular Black Box: Vehicle Violation Detector".

Public dataset record:

- Title: BYD Vehicle BMI160 IMU Dataset for Harsh Braking and Lane Change Events on Sri Lankan Urban Roads
- Zenodo: https://zenodo.org/records/20807506
- DOI: https://doi.org/10.5281/zenodo.20807506
- Kaggle mirror: https://www.kaggle.com/datasets/dinupadevinda/byd-atto-bmi160-imu-driving-events
- Version: 1.0.0
- License: CC BY 4.0

The local training file used by the notebook was `raw data/lanechange_all.csv`.

Each row contains vehicle motion sensor readings:

```text
timestamp
acc_x, acc_y, acc_z
gyro_x, gyro_y, gyro_z
event_class
source_file
```

Collection setup from the public dataset record:

- Vehicle: BYD Atto
- Sensor: BMI160 6-axis accelerometer and gyroscope
- Edge device: Raspberry Pi 4B over I2C
- Road context: Sri Lankan urban roads
- Mounting: sensor board mounted flat inside the vehicle
- Axis mapping: `+X` forward, `+Y` vehicle left, `+Z` up/gravity axis

`event_class` uses left/right lane-change labels in the raw data, but the final model merges both directions into one binary target:

```text
normal driving: event_class == 0
lane-change event: abs(event_class) > 0
```

Left/right direction is used only for sanity checks and visualization, not as the final prediction target.

## Preprocessing

- Parse timestamps and sort each recording by time.
- Resample each recording to 20 Hz.
- Interpolate missing sensor values after resampling.
- Build 3.5-second windows with a 0.25-second stride.
- Use run-level folds to reduce leakage across recordings.

## Features

Raw channels:

```text
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
```

Derived channels:

```text
acc_mag, gyro_mag
acc_*_diff, gyro_*_diff
acc_jerk_mag, gyro_diff_mag
roll_est, pitch_est
```

Filtered companion channels are also generated for the final model, including `*_lp`, derivative, jerk, and roll/pitch variants.

Each window is converted into summary statistics:

```text
mean, std, min, max, 10th percentile, 90th percentile, energy, mean absolute value, last-first delta
```

## Limitations

- The dataset is small and collected from limited driving sessions.
- False positives are high because the selected threshold favors recall.
- Sensor mounting, road surface, speed, and vehicle type can change IMU patterns.
- Raw full datasets are excluded from this GitHub copy; only small samples are included for inference checks.
