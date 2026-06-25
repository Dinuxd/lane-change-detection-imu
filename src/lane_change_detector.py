#!/usr/bin/env python3
"""Run the trained IMU lane-change detector on a CSV file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_lane_change_detector.joblib"
DEFAULT_METADATA_PATH = BASE_DIR / "models" / "best_lane_change_metadata.json"

TIME_COL = "timestamp"
LABEL_COL = "event_class"
SOURCE_COL = "source_file"
SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]

TARGET_HZ = 20
DT = 1.0 / TARGET_HZ
FREQ = f"{int(round(1000 / TARGET_HZ))}ms"
WINDOW_SECONDS = 3.5
STRIDE_SECONDS = 0.25
WINDOW_LEN = int(round(WINDOW_SECONDS * TARGET_HZ))
STRIDE_LEN = max(1, int(round(STRIDE_SECONDS * TARGET_HZ)))
CLUSTER_GAP_SECONDS = 1.0


def parse_timestamp_series(ts: pd.Series) -> pd.Series:
    values = ts.astype(str).str.strip().str.replace(r":(\d{3})$", r".\1", regex=True)
    parsed = pd.to_datetime(values, format="%d-%m-%Y %H:%M:%S.%f", errors="coerce")
    fallback = pd.to_datetime(values, errors="coerce", dayfirst=True)
    return parsed.fillna(fallback)


def smooth_signal(values: np.ndarray) -> np.ndarray:
    x = pd.Series(values, dtype="float64").interpolate(limit_direction="both").to_numpy()
    try:
        from scipy.signal import butter, savgol_filter, sosfiltfilt

        if len(x) > 18:
            sos = butter(4, 4.0, btype="lowpass", fs=TARGET_HZ, output="sos")
            x = sosfiltfilt(sos, x)
        if len(x) >= 7:
            window = 7 if len(x) >= 7 else len(x) | 1
            x = savgol_filter(x, window_length=window, polyorder=2)
        return x.astype(np.float32)
    except Exception:
        return pd.Series(x).rolling(7, min_periods=1, center=True).mean().to_numpy(dtype=np.float32)


def clean_raw_data(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    missing = [col for col in [TIME_COL, *SENSOR_COLS] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    if SOURCE_COL not in out.columns:
        out[SOURCE_COL] = source_name
    if LABEL_COL not in out.columns:
        out[LABEL_COL] = 0

    out["timestamp_dt"] = parse_timestamp_series(out[TIME_COL])
    for col in [*SENSOR_COLS, LABEL_COL]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    valid = out[["timestamp_dt", *SENSOR_COLS]].notna().all(axis=1)
    out = out.loc[valid].copy()
    out[LABEL_COL] = out[LABEL_COL].fillna(0).astype(int)
    return out.sort_values([SOURCE_COL, "timestamp_dt"]).reset_index(drop=True)


def add_motion_features(out: pd.DataFrame) -> pd.DataFrame:
    ax, ay, az = out["acc_x"], out["acc_y"], out["acc_z"]
    gx, gy, gz = out["gyro_x"], out["gyro_y"], out["gyro_z"]
    out["acc_mag"] = np.sqrt(ax * ax + ay * ay + az * az)
    out["gyro_mag"] = np.sqrt(gx * gx + gy * gy + gz * gz)
    for col in SENSOR_COLS:
        out[f"{col}_diff"] = out[col].diff().fillna(0) / DT
    out["acc_jerk_mag"] = np.sqrt(out["acc_x_diff"] ** 2 + out["acc_y_diff"] ** 2 + out["acc_z_diff"] ** 2)
    out["gyro_diff_mag"] = np.sqrt(out["gyro_x_diff"] ** 2 + out["gyro_y_diff"] ** 2 + out["gyro_z_diff"] ** 2)

    eps = 1e-6
    out["roll_est"] = np.arctan2(out["acc_y"], out["acc_z"] + eps)
    out["pitch_est"] = np.arctan2(-out["acc_x"], np.sqrt(out["acc_y"] ** 2 + out["acc_z"] ** 2) + eps)
    return out


def add_filtered_features(out: pd.DataFrame) -> pd.DataFrame:
    for col in SENSOR_COLS:
        out[f"{col}_lp"] = smooth_signal(out[col].to_numpy(dtype=float))

    ax, ay, az = out["acc_x_lp"], out["acc_y_lp"], out["acc_z_lp"]
    gx, gy, gz = out["gyro_x_lp"], out["gyro_y_lp"], out["gyro_z_lp"]
    out["acc_mag_lp"] = np.sqrt(ax * ax + ay * ay + az * az)
    out["gyro_mag_lp"] = np.sqrt(gx * gx + gy * gy + gz * gz)
    for col in SENSOR_COLS:
        out[f"{col}_lp_diff"] = out[f"{col}_lp"].diff().fillna(0) / DT
    out["acc_jerk_mag_lp"] = np.sqrt(out["acc_x_lp_diff"] ** 2 + out["acc_y_lp_diff"] ** 2 + out["acc_z_lp_diff"] ** 2)
    out["gyro_diff_mag_lp"] = np.sqrt(out["gyro_x_lp_diff"] ** 2 + out["gyro_y_lp_diff"] ** 2 + out["gyro_z_lp_diff"] ** 2)

    eps = 1e-6
    out["roll_est_lp"] = np.arctan2(out["acc_y_lp"], out["acc_z_lp"] + eps)
    out["pitch_est_lp"] = np.arctan2(
        -out["acc_x_lp"],
        np.sqrt(out["acc_y_lp"] ** 2 + out["acc_z_lp"] ** 2) + eps,
    )
    return out


def preprocess_by_source(clean: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for source, group in clean.groupby(SOURCE_COL, sort=True):
        group = group.sort_values("timestamp_dt").drop_duplicates("timestamp_dt").set_index("timestamp_dt")
        sensors = group[SENSOR_COLS].resample(FREQ).mean().interpolate("time", limit_direction="both")
        labels = group[[LABEL_COL]].resample(FREQ).nearest().ffill().bfill()
        out = sensors.join(labels)
        out[LABEL_COL] = out[LABEL_COL].round().astype(int)
        out["target"] = (out[LABEL_COL].abs() > 0).astype(int)
        out[SOURCE_COL] = source
        out["ts"] = out.index
        out = out.reset_index(drop=True)
        out["sample_idx"] = np.arange(len(out))
        out = add_filtered_features(add_motion_features(out))
        frames.append(out)

    if not frames:
        raise ValueError("No valid rows were available after preprocessing.")
    return pd.concat(frames, ignore_index=True)


def build_scan_source(source_df: pd.DataFrame, source: str, feature_cols: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    source_df = source_df.reset_index(drop=True)
    missing = [col for col in feature_cols if col not in source_df.columns]
    if missing:
        raise ValueError(f"Missing engineered features: {missing}")
    if len(source_df) < WINDOW_LEN:
        return np.empty((0, WINDOW_LEN, len(feature_cols)), dtype=np.float32), pd.DataFrame()

    x_values = source_df[feature_cols].to_numpy(np.float32)
    windows = []
    rows = []
    for start in range(0, len(source_df) - WINDOW_LEN + 1, STRIDE_LEN):
        end = start + WINDOW_LEN
        center = start + WINDOW_LEN // 2
        windows.append(x_values[start:end])
        rows.append(
            {
                "source_file": source,
                "start_idx": int(start),
                "end_idx": int(end - 1),
                "center_idx": int(center),
                "start_ts": source_df["ts"].iloc[start],
                "end_ts": source_df["ts"].iloc[end - 1],
                "center_ts": source_df["ts"].iloc[center],
            }
        )

    return np.stack(windows).astype(np.float32), pd.DataFrame(rows)


def build_scan(processed: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    all_windows = []
    all_meta = []
    for source, source_df in processed.groupby(SOURCE_COL, sort=True):
        windows, meta = build_scan_source(source_df, str(source), feature_cols)
        if len(meta):
            all_windows.append(windows)
            all_meta.append(meta)
    if not all_meta:
        return np.empty((0, WINDOW_LEN, len(feature_cols)), dtype=np.float32), pd.DataFrame()
    return np.concatenate(all_windows), pd.concat(all_meta, ignore_index=True)


def summarize_windows(x: np.ndarray) -> np.ndarray:
    parts = [
        x.mean(axis=1),
        x.std(axis=1),
        x.min(axis=1),
        x.max(axis=1),
        np.quantile(x, 0.10, axis=1),
        np.quantile(x, 0.90, axis=1),
        np.mean(x**2, axis=1),
        np.mean(np.abs(x), axis=1),
        x[:, -1, :] - x[:, 0, :],
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


def transform_sequence(x: np.ndarray, preprocessor: dict) -> np.ndarray:
    shape = x.shape
    flat = np.clip(x.reshape(-1, shape[-1]), preprocessor["lower"], preprocessor["upper"])
    return preprocessor["scaler"].transform(flat).reshape(shape).astype(np.float32)


def predict_scores(bundle: dict, x_raw: np.ndarray) -> np.ndarray:
    if bundle["kind"] != "tabular":
        raise ValueError(f"This runner supports the final tabular model, not kind={bundle['kind']!r}")
    x_scaled = transform_sequence(x_raw, bundle["pre"])
    stats = bundle["stats_scaler"].transform(summarize_windows(x_scaled)).astype(np.float32)
    estimator = bundle["estimator"]
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(stats)[:, 1].astype(float)
    raw = estimator.decision_function(stats)
    return (1.0 / (1.0 + np.exp(-raw))).astype(float)


def cluster_predictions(predictions: pd.DataFrame) -> list[dict]:
    hits = predictions[predictions["prediction"] == 1].copy()
    if hits.empty:
        return []

    clusters = []
    max_gap = int(round(CLUSTER_GAP_SECONDS * TARGET_HZ))
    for source, source_hits in hits.groupby(SOURCE_COL, sort=True):
        current = []
        last_center = None
        for _, row in source_hits.sort_values("center_idx").iterrows():
            if last_center is None or int(row["center_idx"]) - last_center <= max_gap:
                current.append(row)
            else:
                clusters.append(make_cluster(source, current))
                current = [row]
            last_center = int(row["center_idx"])
        if current:
            clusters.append(make_cluster(source, current))
    return clusters


def make_cluster(source: str, rows: list[pd.Series]) -> dict:
    frame = pd.DataFrame(rows)
    return {
        "source_file": source,
        "start_ts": str(frame["center_ts"].min()),
        "end_ts": str(frame["center_ts"].max()),
        "max_score": float(frame["score"].max()),
        "windows": int(len(frame)),
    }


def predict_csv(csv_path: Path, model_path: Path = DEFAULT_MODEL_PATH, threshold: float | None = None) -> tuple[pd.DataFrame, list[dict], dict]:
    bundle = joblib.load(model_path)
    feature_cols = list(bundle["feature_cols"])
    threshold_value = float(bundle.get("threshold", 0.5) if threshold is None else threshold)

    raw = pd.read_csv(csv_path)
    clean = clean_raw_data(raw, source_name=csv_path.name)
    processed = preprocess_by_source(clean)
    windows, meta = build_scan(processed, feature_cols)
    if len(meta) == 0:
        raise ValueError(f"Need at least {WINDOW_LEN} resampled rows to score a window.")

    scores = predict_scores(bundle, windows)
    predictions = meta.copy()
    predictions["score"] = scores
    predictions["threshold"] = threshold_value
    predictions["prediction"] = (scores >= threshold_value).astype(int)
    clusters = cluster_predictions(predictions)
    summary = {
        "csv": str(csv_path),
        "windows_scored": int(len(predictions)),
        "threshold": threshold_value,
        "max_score": float(predictions["score"].max()),
        "predicted_windows": int(predictions["prediction"].sum()),
        "event_clusters": clusters,
    }
    return predictions, clusters, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run IMU lane-change detection on a CSV file.")
    parser.add_argument("--csv", required=True, help="Input IMU CSV path.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to best_lane_change_detector.joblib.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold override.")
    parser.add_argument("--out", default=None, help="Optional output CSV path for window scores.")
    parser.add_argument("--json", action="store_true", help="Print full summary JSON.")
    args = parser.parse_args()

    predictions, _, summary = predict_csv(Path(args.csv), Path(args.model), args.threshold)
    if args.out:
        out_df = predictions.copy()
        for col in ["start_ts", "end_ts", "center_ts"]:
            out_df[col] = out_df[col].astype(str)
        out_df.to_csv(args.out, index=False)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Windows scored: {summary['windows_scored']}")
        print(f"Max score: {summary['max_score']:.6f}")
        print(f"Predicted lane-change windows: {summary['predicted_windows']}")
        print(f"Event clusters: {len(summary['event_clusters'])}")
        if args.out:
            print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
