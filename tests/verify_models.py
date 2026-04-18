# tests/verify_models.py
# Verify Isolation Forest models detect known failure patterns

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.isolation_forest_model import (
    load_model, score_reading, get_feature_columns,
    fetch_history, readings_to_dataframe, engineer_features
)
from shared.config import MACHINE_IDS, BASELINES, SENSOR_KEY_MAP

print("=" * 60)
print("MODEL VERIFICATION")
print("=" * 60)

# ─── Test 1: Score actual historical data ─────────────────
print("\n[TEST 1] Score actual historical readings\n")

for mid in MACHINE_IDS:
    readings = fetch_history(mid)
    df = readings_to_dataframe(readings, mid)
    features_df = engineer_features(df, mid)
    feature_cols = get_feature_columns()

    # Score last 100 readings (most degraded for failing machines)
    scores = []
    for i in range(len(features_df) - 100, len(features_df)):
        row = {col: features_df[col].iloc[i] for col in feature_cols if col in features_df.columns}
        result = score_reading(row, mid)
        scores.append(result["anomaly_score"])

    avg = sum(scores) / len(scores)
    max_s = max(scores)
    anomaly_count = sum(1 for s in scores if s > 0.5)

    print(f"  {mid} (last 100 readings):")
    print(f"    Avg score: {avg:.3f}")
    print(f"    Max score: {max_s:.3f}")
    print(f"    Anomalies (>0.5): {anomaly_count}/100")

    # Score first 100 readings (should be healthy)
    scores_early = []
    for i in range(30, 130):
        row = {col: features_df[col].iloc[i] for col in feature_cols if col in features_df.columns}
        result = score_reading(row, mid)
        scores_early.append(result["anomaly_score"])

    avg_early = sum(scores_early) / len(scores_early)
    anomaly_early = sum(1 for s in scores_early if s > 0.5)

    print(f"    Early avg score: {avg_early:.3f}")
    print(f"    Early anomalies: {anomaly_early}/100")
    print()

# ─── Test 2: Synthetic extreme readings ───────────────────
print("\n[TEST 2] Synthetic extreme readings\n")

feature_cols = get_feature_columns()

# CNC_01: Simulate high vibration + high temp (bearing wear)
print("  CNC_01 — Simulating bearing wear:")
normal = {col: 0.0 for col in feature_cols}
normal["temp_raw"] = 72
normal["vib_raw"] = 1.8
normal["rpm_raw"] = 1480
normal["current_raw"] = 12.5

extreme = {col: 0.0 for col in feature_cols}
extreme["temp_raw"] = 90          # +18 above baseline
extreme["vib_raw"] = 5.5          # +3.7 above baseline
extreme["current_raw"] = 15.5     # +3 above baseline
extreme["rpm_raw"] = 1480
extreme["temp_baseline_dev"] = 25.0
extreme["vib_baseline_dev"] = 205.0
extreme["current_baseline_dev"] = 24.0
extreme["vib_zscore"] = 3.5
extreme["temp_zscore"] = 2.8

normal_result = score_reading(normal, "CNC_01")
extreme_result = score_reading(extreme, "CNC_01")
print(f"    Normal:  score={normal_result['anomaly_score']:.3f}, anomaly={normal_result['is_anomaly']}")
print(f"    Extreme: score={extreme_result['anomaly_score']:.3f}, anomaly={extreme_result['is_anomaly']}")
print(f"    ✓ Extreme > Normal: {extreme_result['anomaly_score'] > normal_result['anomaly_score']}")

# CNC_02: Simulate thermal runaway
print("\n  CNC_02 — Simulating thermal runaway:")
normal2 = {col: 0.0 for col in feature_cols}
normal2["temp_raw"] = 68
normal2["vib_raw"] = 1.5
normal2["rpm_raw"] = 1490
normal2["current_raw"] = 11.8

spike = {col: 0.0 for col in feature_cols}
spike["temp_raw"] = 115           # way above baseline
spike["current_raw"] = 23        # way above baseline
spike["vib_raw"] = 1.5
spike["rpm_raw"] = 1490
spike["temp_baseline_dev"] = 69.0
spike["current_baseline_dev"] = 95.0
spike["temp_zscore"] = 5.0
spike["current_zscore"] = 4.0
spike["temp_current_ratio"] = 5.0

normal2_result = score_reading(normal2, "CNC_02")
spike_result = score_reading(spike, "CNC_02")
print(f"    Normal:  score={normal2_result['anomaly_score']:.3f}, anomaly={normal2_result['is_anomaly']}")
print(f"    Spike:   score={spike_result['anomaly_score']:.3f}, anomaly={spike_result['is_anomaly']}")
print(f"    ✓ Spike > Normal: {spike_result['anomaly_score'] > normal2_result['anomaly_score']}")

# CONVEYOR_04: Should stay low — use realistic feature values
print("\n  CONVEYOR_04 — Should stay calm:")
conv_normal = {col: 0.0 for col in feature_cols}
conv_normal["temp_raw"] = 45
conv_normal["vib_raw"] = 0.9
conv_normal["rpm_raw"] = 720
conv_normal["current_raw"] = 8.5
# Realistic rolling stats (stable machine)
conv_normal["temp_roll_mean"] = 45.0
conv_normal["vib_roll_mean"] = 0.9
conv_normal["rpm_roll_mean"] = 720.0
conv_normal["current_roll_mean"] = 8.5
conv_normal["temp_roll_std"] = 0.5
conv_normal["vib_roll_std"] = 0.1
conv_normal["rpm_roll_std"] = 2.0
conv_normal["current_roll_std"] = 0.3
conv_normal["temp_zscore"] = 0.0
conv_normal["vib_zscore"] = 0.0
conv_normal["rpm_zscore"] = 0.0
conv_normal["current_zscore"] = 0.0
conv_normal["temp_baseline_dev"] = 0.0
conv_normal["vib_baseline_dev"] = 0.0
conv_normal["rpm_baseline_dev"] = 0.0
conv_normal["current_baseline_dev"] = 0.0
conv_normal["temp_current_ratio"] = 45.0 / 8.5
conv_normal["vib_rpm_ratio"] = 0.9 / 720.0

conv_result = score_reading(conv_normal, "CONVEYOR_04")
print(f"    Normal:  score={conv_result['anomaly_score']:.3f}, anomaly={conv_result['is_anomaly']}")
print(f"    ✓ Low score (< 0.5): {conv_result['anomaly_score'] < 0.5}")
# ─── Summary ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("EXPECTED RESULTS:")
print("=" * 60)
print("""
  CNC_01:      Late readings should score HIGHER than early
  CNC_02:      Late readings should score HIGHER (thermal events)
  PUMP_03:     Late readings should score HIGHER (cavitation)
  CONVEYOR_04: Both early and late should be LOW

  Synthetic extreme readings should score MUCH higher than normal
  CONVEYOR_04 normal should stay below 0.5
""")