# ml/isolation_forest_model.py
# Isolation Forest anomaly detection — one model per machine
# Train on historical data, expose score_reading() for live use

import os
import sys
import json
import pickle
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.config import (
    ENDPOINTS, MACHINE_IDS, BASELINES, SENSOR_KEY_MAP,
    SENSOR_COLUMNS, BASELINE_KEYS, MODEL_PATHS, ROLLING_WINDOW
)


# ════════════════════════════════════════════════════════════
# SECTION 1: FETCH HISTORICAL DATA
# ════════════════════════════════════════════════════════════

def fetch_history(machine_id: str) -> list:
    """Fetch historical readings for one machine."""
    url = ENDPOINTS["history"].format(machine_id=machine_id)
    print(f"[FETCH] Fetching history for {machine_id}...")
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        readings = data.get("readings", [])
        print(f"[FETCH] {machine_id}: {len(readings)} readings")
        return readings
    except Exception as e:
        print(f"[FETCH] ERROR {machine_id}: {e}")
        return []


def fetch_all_history() -> dict:
    """Fetch history for all 4 machines. Returns {machine_id: [readings]}."""
    all_data = {}
    total = 0
    for mid in MACHINE_IDS:
        readings = fetch_history(mid)
        all_data[mid] = readings
        total += len(readings)
    print(f"[FETCH] Total: {total} readings\n")
    return all_data


# ════════════════════════════════════════════════════════════
# SECTION 2: FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════

def readings_to_dataframe(readings: list, machine_id: str) -> pd.DataFrame:
    """Convert list of reading dicts to a clean DataFrame."""
    df = pd.DataFrame(readings)

    # Ensure correct column types
    for col in SENSOR_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Extract hour of day
    df["hour_of_day"] = df["timestamp"].dt.hour

    return df


def engineer_features(df: pd.DataFrame, machine_id: str) -> pd.DataFrame:
    """
    Build ML features from raw sensor readings.

    Features per sensor (temp, vib, rpm, current):
      - raw value
      - rolling mean (30-window)
      - rolling std (30-window)
      - z-score (deviation from rolling mean)
      - rate of change (delta from previous)
      - baseline deviation (% from baseline)

    Cross-sensor features:
      - temp / current ratio
      - vib / rpm ratio

    Time feature:
      - hour_of_day
    """
    baseline = BASELINES[machine_id]
    features = pd.DataFrame(index=df.index)

    for short_key, full_key in SENSOR_KEY_MAP.items():
        if full_key not in df.columns:
            continue

        raw = df[full_key]
        base_val = baseline[short_key]

        # Raw value
        features[f"{short_key}_raw"] = raw

        # Rolling mean
        roll_mean = raw.rolling(window=ROLLING_WINDOW, min_periods=1).mean()
        features[f"{short_key}_roll_mean"] = roll_mean

        # Rolling std
        roll_std = raw.rolling(window=ROLLING_WINDOW, min_periods=1).std().fillna(0)
        features[f"{short_key}_roll_std"] = roll_std

        # Z-score (from rolling stats)
        safe_std = roll_std.replace(0, 1)
        features[f"{short_key}_zscore"] = (raw - roll_mean) / safe_std

        # Rate of change
        features[f"{short_key}_delta"] = raw.diff().fillna(0)

        # Baseline deviation (percentage)
        if base_val != 0:
            features[f"{short_key}_baseline_dev"] = ((raw - base_val) / abs(base_val)) * 100
        else:
            features[f"{short_key}_baseline_dev"] = 0.0

    # Cross-sensor ratios
    if "temperature_C" in df.columns and "current_A" in df.columns:
        safe_current = df["current_A"].replace(0, 1)
        features["temp_current_ratio"] = df["temperature_C"] / safe_current

    if "vibration_mm_s" in df.columns and "rpm" in df.columns:
        safe_rpm = df["rpm"].replace(0, 1)
        features["vib_rpm_ratio"] = df["vibration_mm_s"] / safe_rpm

    # Hour of day
    features["hour_of_day"] = df["hour_of_day"]

    # Fill any remaining NaN
    features = features.fillna(0)

    # Replace infinities
    features = features.replace([np.inf, -np.inf], 0)

    return features


def get_feature_columns() -> list:
    """Return the ordered list of feature column names."""
    cols = []
    for short_key in BASELINE_KEYS:
        cols.extend([
            f"{short_key}_raw",
            f"{short_key}_roll_mean",
            f"{short_key}_roll_std",
            f"{short_key}_zscore",
            f"{short_key}_delta",
            f"{short_key}_baseline_dev",
        ])
    cols.extend(["temp_current_ratio", "vib_rpm_ratio", "hour_of_day"])
    return cols


# ════════════════════════════════════════════════════════════
# SECTION 3: TRAIN ISOLATION FOREST
# ════════════════════════════════════════════════════════════

def train_one_machine(readings: list, machine_id: str) -> dict:
    """
    Train Isolation Forest for one machine.
    Returns dict with model, scaler, and metadata.
    """
    # Convert to DataFrame
    df = readings_to_dataframe(readings, machine_id)

    # Filter to only "running" status (normal behavior)
    running_mask = df["status"] == "running"
    running_count = running_mask.sum()
    total_count = len(df)
    print(f"[TRAIN] {machine_id}: {running_count} running out of {total_count} total readings")

    df_running = df[running_mask].copy().reset_index(drop=True)

    if len(df_running) < ROLLING_WINDOW + 10:
        print(f"[TRAIN] {machine_id}: Not enough running data, skipping")
        return None

    # Engineer features on running data
    features_df = engineer_features(df_running, machine_id)
    feature_cols = get_feature_columns()

    # Ensure all expected columns exist
    for col in feature_cols:
        if col not in features_df.columns:
            features_df[col] = 0.0

    X = features_df[feature_cols].values

    # Skip first ROLLING_WINDOW rows (incomplete rolling stats)
    X = X[ROLLING_WINDOW:]

    print(f"[TRAIN] {machine_id}: {X.shape[0]} samples, {X.shape[1]} features")

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    # contamination="auto" lets sklearn decide
    # n_estimators=200 for good coverage
    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    # Score training data to check anomaly rate
    train_scores = model.decision_function(X_scaled)
    train_predictions = model.predict(X_scaled)
    anomaly_rate = (train_predictions == -1).sum() / len(train_predictions) * 100
    print(f"[TRAIN] {machine_id} trained. Anomaly rate on training data: {anomaly_rate:.1f}%")

    # Save model and scaler
    save_dir = MODEL_PATHS["isolation_forest"]
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, f"{machine_id}_model.pkl")
    scaler_path = os.path.join(save_dir, f"{machine_id}_scaler.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"[TRAIN] {machine_id} saved to {save_dir}\n")

    return {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "anomaly_rate": anomaly_rate,
    }


def train_all() -> dict:
    """Train Isolation Forest for all machines. Returns {machine_id: {model, scaler, ...}}."""
    all_history = fetch_all_history()
    trained = {}

    for mid in MACHINE_IDS:
        readings = all_history.get(mid, [])
        if not readings:
            print(f"[TRAIN] {mid}: no readings, skipping")
            continue
        result = train_one_machine(readings, mid)
        if result:
            trained[mid] = result

    print(f"[DONE] {len(trained)} Isolation Forest models trained and saved.")
    return trained


# ════════════════════════════════════════════════════════════
# SECTION 4: LOAD & SCORE (used by Sensor Agent at runtime)
# ════════════════════════════════════════════════════════════

# Cache loaded models in memory
_loaded_models = {}


def load_model(machine_id: str) -> dict:
    """Load a trained model + scaler from disk. Caches in memory."""
    if machine_id in _loaded_models:
        return _loaded_models[machine_id]

    save_dir = MODEL_PATHS["isolation_forest"]
    model_path = os.path.join(save_dir, f"{machine_id}_model.pkl")
    scaler_path = os.path.join(save_dir, f"{machine_id}_scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Model not found for {machine_id}. Run training first.")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    result = {
        "model": model,
        "scaler": scaler,
        "feature_cols": get_feature_columns(),
    }
    _loaded_models[machine_id] = result
    return result


def score_reading(feature_vector: dict, machine_id: str) -> dict:
    """
    Score a single reading's engineered features.

    Args:
        feature_vector: dict of {feature_name: value} matching get_feature_columns()
        machine_id: which machine's model to use

    Returns:
        {
            "anomaly_score": float 0-1 (higher = more anomalous),
            "is_anomaly": bool,
            "raw_score": float (sklearn decision_function output),
            "contributing_features": list of top 3 feature names
        }
    """
    loaded = load_model(machine_id)
    model = loaded["model"]
    scaler = loaded["scaler"]
    feature_cols = loaded["feature_cols"]

    # Build feature array in correct order
    X = np.array([[feature_vector.get(col, 0.0) for col in feature_cols]])
    X_scaled = scaler.transform(X)

    # sklearn decision_function: lower = more anomalous
    raw_score = model.decision_function(X_scaled)[0]
    prediction = model.predict(X_scaled)[0]  # 1 = normal, -1 = anomaly

    # Convert to 0-1 score where higher = more anomalous
    # decision_function typically ranges from about -0.5 to 0.5
    # We normalize: score = max(0, min(1, 0.5 - raw_score))
    anomaly_score = max(0.0, min(1.0, 0.5 - (raw_score * 1.8)))

    # Find contributing features (highest absolute z-scores in scaled space)
    abs_scaled = np.abs(X_scaled[0])
    top_indices = np.argsort(abs_scaled)[-3:][::-1]
    contributing = [feature_cols[i] for i in top_indices]

    return {
        "anomaly_score": round(anomaly_score, 4),
        "is_anomaly": prediction == -1,
        "raw_score": round(raw_score, 4),
        "contributing_features": contributing,
    }


# ════════════════════════════════════════════════════════════
# SECTION 5: MAIN (run training)
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("ISOLATION FOREST TRAINING")
    print("=" * 60 + "\n")
    trained = train_all()

    # Quick verification: load and score a dummy reading
    print("\n" + "=" * 60)
    print("VERIFICATION: Load and score test reading")
    print("=" * 60 + "\n")

    for mid in MACHINE_IDS:
        if mid not in trained:
            continue
        try:
            loaded = load_model(mid)
            # Create a dummy feature vector (all zeros = baseline-like)
            dummy = {col: 0.0 for col in get_feature_columns()}
            result = score_reading(dummy, mid)
            print(f"[VERIFY] {mid}: score={result['anomaly_score']}, "
                  f"anomaly={result['is_anomaly']}, "
                  f"top_features={result['contributing_features']}")
        except Exception as e:
            print(f"[VERIFY] {mid}: ERROR - {e}")

    print("\n[COMPLETE] Step 4 finished. Models ready for live scoring.")