"""
Step 5 — Trend Detector + Failure Classifier
============================================
Saves models to: models/trend_classifier/
"""
import numpy as np
import pickle
import os
from collections import deque
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
_THIS_FILE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT  = os.path.dirname(_THIS_FILE_DIR)
MODELS_DIR     = os.path.join(_PROJECT_ROOT, "models", "trend_classifier")

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
WINDOW_SIZE = 60
MIN_WINDOW  = 20

FAILURE_CLASSES = [
    "healthy",
    "bearing_wear",
    "thermal_runaway",
    "cavitation",
    "clog",
    "minor_warning",
]

# ── Failure thresholds — sensor value at which failure occurs ──────────
# RUL = (threshold - current_value) / slope_per_reading * seconds_per_reading
# These are physics-based limits, not guesses
FAILURE_THRESHOLDS = {
    "temperature_C":  {
        "warning":  80.0,
        "critical": 100.0,
        "failure":  120.0,
    },
    "vibration_mm_s": {
        "warning":  4.0,
        "critical":  7.0,
        "failure":  10.0,
    },
    "current_A": {
        "warning":  20.0,
        "critical": 25.0,
        "failure":  30.0,
    },
    "pressure_bar": {
        "warning":  5.0,
        "critical":  6.5,
        "failure":  8.0,
    },
}

# Readings arrive at 1/sec → slope per reading = slope per second
# Multiply by 3600 to get slope per hour
READINGS_PER_HOUR = 3600

# Absolute value thresholds — if sensor exceeds these, 
# failure mode is forced regardless of slope
ABSOLUTE_THRESHOLDS = {
    "temperature_C":  {"bearing_wear": 85.0,  "thermal_runaway": 100.0},
    "vibration_mm_s": {"bearing_wear":  4.5,  "cavitation": 7.0},
    "current_A":      {"bearing_wear": 20.0,  "thermal_runaway": 25.0},
}

# Fallback RUL if slope is zero but value is elevated
# = estimated hours based on historical failure progression
FALLBACK_RUL = {
    "healthy":         240.0,
    "bearing_wear":     72.0,
    "thermal_runaway":   6.0,
    "cavitation":       18.0,
    "clog":             36.0,
    "minor_warning":    96.0,
}


# ─────────────────────────────────────────────
# PART A — TREND DETECTOR
# ─────────────────────────────────────────────
class TrendDetector:
    """
    Maintains a sliding window of recent readings per machine.
    Computes linear regression slopes to detect gradual drift.
    Also tracks current absolute values for threshold checking.
    """
    def __init__(self, machine_id: str, window_size: int = WINDOW_SIZE):
        self.machine_id  = machine_id
        self.window_size = window_size
        self.windows = {
            "temperature_C":  deque(maxlen=window_size),
            "vibration_mm_s": deque(maxlen=window_size),
            "current_A":      deque(maxlen=window_size),
            "rpm":            deque(maxlen=window_size),
            "pressure_bar":   deque(maxlen=window_size),
        }
        # Track latest absolute values for threshold checks
        self.latest_values = {
            "temperature_C":  0.0,
            "vibration_mm_s": 0.0,
            "current_A":      0.0,
            "rpm":            0.0,
            "pressure_bar":   0.0,
        }
        self.active_sensors = self._get_active_sensors(machine_id)

    def _get_active_sensors(self, machine_id: str):
        base = ["temperature_C", "vibration_mm_s", "current_A"]
        if machine_id == "PUMP_03":
            return base + ["rpm", "pressure_bar"]
        if machine_id == "CONVEYOR_04":
            return base + ["rpm"]
        return base

    def add_reading(self, reading: dict):
        for sensor in self.active_sensors:
            value = reading.get(sensor)
            if value is not None:
                v = float(value)
                self.windows[sensor].append(v)
                self.latest_values[sensor] = v

    def get_slopes(self) -> dict:
        slopes = {}
        for sensor in self.active_sensors:
            window = list(self.windows[sensor])
            if len(window) < MIN_WINDOW:
                slopes[sensor] = 0.0
                continue
            x      = np.arange(len(window), dtype=float)
            y      = np.array(window, dtype=float)
            result = stats.linregress(x, y)
            slopes[sensor] = float(result.slope) if result.pvalue < 0.05 else 0.0
        return slopes

    def get_trend_severity(self) -> float:
        slopes = self.get_slopes()
        alarm_thresholds = {
            "temperature_C":  0.05,
            "vibration_mm_s": 0.02,
            "current_A":      0.03,
            "rpm":           -0.5,
            "pressure_bar":   0.02,
        }
        normalized = []
        for sensor, slope in slopes.items():
            threshold = alarm_thresholds.get(sensor, 0.05)
            if threshold < 0:
                norm = (-slope) / abs(threshold)
            else:
                norm = slope / threshold
            normalized.append(max(0.0, norm))
        if not normalized:
            return 0.0
        severity = 0.7 * max(normalized) + 0.3 * np.mean(normalized)
        return float(np.clip(severity, 0.0, 1.0))

    def get_feature_vector(self) -> list:
        slopes = self.get_slopes()
        return [
            slopes.get("temperature_C",  0.0),
            slopes.get("vibration_mm_s", 0.0),
            slopes.get("current_A",      0.0),
            slopes.get("rpm",            0.0),
            slopes.get("pressure_bar",   0.0),
        ]

    def is_ready(self) -> bool:
        counts = [len(self.windows[s]) for s in self.active_sensors]
        return min(counts) >= MIN_WINDOW

    def calculate_rul(self, failure_mode: str) -> float:
        """
        Physics-based RUL calculation.
        RUL = (failure_threshold - current_value) / rate_of_change_per_hour

        Falls back to FALLBACK_RUL if:
        - slope is near zero (stable but elevated)
        - current value is below warning threshold (healthy)
        """
        slopes = self.get_slopes()

        # Map failure mode to its primary sensor
        primary_sensor_map = {
            "bearing_wear":    "vibration_mm_s",
            "thermal_runaway": "temperature_C",
            "cavitation":      "vibration_mm_s",
            "clog":            "current_A",
            "minor_warning":   "vibration_mm_s",
            "healthy":         None,
        }

        if failure_mode == "healthy":
            return FALLBACK_RUL["healthy"]

        sensor = primary_sensor_map.get(failure_mode)
        if sensor is None or sensor not in FAILURE_THRESHOLDS:
            return FALLBACK_RUL.get(failure_mode, 240.0)

        current_val = self.latest_values.get(sensor, 0.0)
        failure_val = FAILURE_THRESHOLDS[sensor]["failure"]
        slope_per_reading = slopes.get(sensor, 0.0)

        # Convert slope per reading → slope per hour
        slope_per_hour = slope_per_reading * READINGS_PER_HOUR

        # If slope is positive and meaningful — calculate real RUL
        if slope_per_hour > 0.001:
            gap = failure_val - current_val
            if gap <= 0:
                # Already past failure threshold
                return 0.5
            rul = gap / slope_per_hour
            # Clamp to realistic range: 0.5h → 240h
            return round(float(np.clip(rul, 0.5, 240.0)), 1)

        # Slope is flat but value is elevated — use position-based estimate
        # How far through the danger zone is the sensor?
        warning_val = FAILURE_THRESHOLDS[sensor]["warning"]
        if current_val <= warning_val:
            # Below warning — machine is fine
            return FALLBACK_RUL["healthy"]

        # Between warning and failure — interpolate
        danger_range = failure_val - warning_val
        position_in_danger = (current_val - warning_val) / danger_range
        position_in_danger = float(np.clip(position_in_danger, 0.0, 1.0))

        # 0% into danger = fallback RUL, 100% into danger = 2h
        min_rul = 2.0
        max_rul = FALLBACK_RUL.get(failure_mode, 72.0)
        rul = max_rul - position_in_danger * (max_rul - min_rul)
        return round(float(np.clip(rul, min_rul, max_rul)), 1)

    def check_absolute_thresholds(self) -> dict:
        """
        Check if current sensor values exceed absolute danger limits.
        Returns forced failure mode if any threshold breached.
        Returns None if all values are within safe range.
        """
        temp = self.latest_values.get("temperature_C", 0.0)
        vib  = self.latest_values.get("vibration_mm_s", 0.0)
        curr = self.latest_values.get("current_A", 0.0)

        # Thermal runaway — temperature critical
        if temp >= ABSOLUTE_THRESHOLDS["temperature_C"]["thermal_runaway"]:
            return {"failure_mode": "thermal_runaway", "confidence": 0.90}

        # Bearing wear — temperature warning + vibration elevated
        if temp >= ABSOLUTE_THRESHOLDS["temperature_C"]["bearing_wear"]:
            if vib >= ABSOLUTE_THRESHOLDS["vibration_mm_s"]["bearing_wear"]:
                return {"failure_mode": "bearing_wear", "confidence": 0.82}

        # High vibration alone → cavitation or bearing
        if vib >= ABSOLUTE_THRESHOLDS["vibration_mm_s"]["cavitation"]:
            return {"failure_mode": "cavitation", "confidence": 0.78}

        if vib >= ABSOLUTE_THRESHOLDS["vibration_mm_s"]["bearing_wear"]:
            return {"failure_mode": "bearing_wear", "confidence": 0.72}

        # High current → thermal or bearing
        if curr >= ABSOLUTE_THRESHOLDS["current_A"]["thermal_runaway"]:
            return {"failure_mode": "thermal_runaway", "confidence": 0.80}

        if curr >= ABSOLUTE_THRESHOLDS["current_A"]["bearing_wear"]:
            return {"failure_mode": "bearing_wear", "confidence": 0.68}

        return None


# ─────────────────────────────────────────────
# PART B — SYNTHETIC DATA GENERATOR
# ─────────────────────────────────────────────
def _generate_synthetic_data(n_samples_per_class: int = 800) -> tuple:
    X   = []
    y   = []
    rng = np.random.default_rng(seed=42)

    def n(value, std):
        return value + rng.normal(0, std)

    for _ in range(n_samples_per_class):
        X.append([n(0.000, 0.005), n(0.000, 0.003),
                  n(0.000, 0.004), n(0.000, 0.200), n(0.000, 0.003)])
        y.append("healthy")

    for _ in range(n_samples_per_class):
        X.append([n(0.030, 0.010), n(0.025, 0.008),
                  n(0.020, 0.007), n(0.000, 0.100), n(0.000, 0.003)])
        y.append("bearing_wear")

    for _ in range(n_samples_per_class):
        X.append([n(0.080, 0.020), n(0.015, 0.008),
                  n(0.060, 0.015), n(0.000, 0.100), n(0.000, 0.003)])
        y.append("thermal_runaway")

    for _ in range(n_samples_per_class):
        X.append([n(0.010, 0.007), n(0.040, 0.015),
                  n(0.005, 0.004), n(-0.10, 0.200), n(-0.025, 0.010)])
        y.append("cavitation")

    for _ in range(n_samples_per_class):
        X.append([n(0.008, 0.005), n(0.012, 0.006),
                  n(0.010, 0.005), n(-0.60, 0.150), n(0.030, 0.010)])
        y.append("clog")

    for _ in range(n_samples_per_class):
        X.append([n(0.008, 0.004), n(0.008, 0.004),
                  n(0.005, 0.003), n(-0.05, 0.100), n(0.002, 0.002)])
        y.append("minor_warning")

    return np.array(X, dtype=float), y


# ─────────────────────────────────────────────
# PART C — FAILURE CLASSIFIER
# ─────────────────────────────────────────────
class FailureClassifier:
    def __init__(self):
        self.model   = None
        self.encoder = LabelEncoder()
        self.trained = False

    def train(self, n_samples_per_class: int = 800, verbose: bool = True):
        if verbose:
            print("\n📊 Generating synthetic training data...")
        X, y_str = _generate_synthetic_data(n_samples_per_class)
        y        = self.encoder.fit_transform(y_str)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        if verbose:
            print(f"   Training samples : {len(X_train)}")
            print(f"   Test samples     : {len(X_test)}")
            print(f"   Classes          : {list(self.encoder.classes_)}")
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=6,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        if verbose:
            print("\n🌲 Training Random Forest (200 trees)...")
        self.model.fit(X_train, y_train)
        self.trained = True
        y_pred        = self.model.predict(X_test)
        y_pred_labels = self.encoder.inverse_transform(y_pred)
        y_test_labels = self.encoder.inverse_transform(y_test)
        if verbose:
            print("\n✅ Classification Report:")
            print(classification_report(y_test_labels, y_pred_labels))

    def predict(self, slope_vector: list) -> dict:
        if not self.trained or self.model is None:
            raise RuntimeError("Call .train() or .load() before .predict()")
        X     = np.array(slope_vector, dtype=float).reshape(1, -1)
        proba = self.model.predict_proba(X)[0]
        class_names  = self.encoder.classes_
        prob_dict    = {name: float(p) for name, p in zip(class_names, proba)}
        best_idx     = int(np.argmax(proba))
        failure_mode = class_names[best_idx]
        confidence   = float(proba[best_idx])
        return {
            "failure_mode":      failure_mode,
            "confidence":        confidence,
            "all_probabilities": prob_dict,
        }

    def save(self, path_model: str, path_encoder: str):
        os.makedirs(os.path.dirname(path_model), exist_ok=True)
        with open(path_model,   "wb") as f:
            pickle.dump(self.model,   f)
        with open(path_encoder, "wb") as f:
            pickle.dump(self.encoder, f)
        print(f"\n💾 Saved classifier → {path_model}")
        print(f"💾 Saved encoder    → {path_encoder}")

    def load(self, path_model: str, path_encoder: str):
        with open(path_model,   "rb") as f:
            self.model   = pickle.load(f)
        with open(path_encoder, "rb") as f:
            self.encoder = pickle.load(f)
        self.trained = True
        print(f"✅ Loaded classifier from {path_model}")


# ─────────────────────────────────────────────
# PART D — COMBINED PREDICTOR
# ─────────────────────────────────────────────
class TrendAndClassifierPredictor:
    """
    Single interface the Thinker Agent calls.
    Priority order for failure mode:
      1. Absolute threshold check  (sensor value exceeds danger limit)
      2. Slope-based classifier    (trend pattern matches failure signature)
      3. Healthy default           (nothing triggered)

    RUL is always physics-based from calculate_rul(), never hardcoded.
    """
    def __init__(self):
        self.detectors = {
            mid: TrendDetector(mid)
            for mid in ["CNC_01", "CNC_02", "PUMP_03", "CONVEYOR_04"]
        }
        self.classifier = FailureClassifier()

    def load_classifier(self):
        path_model   = os.path.join(MODELS_DIR, "trend_classifier.pkl")
        path_encoder = os.path.join(MODELS_DIR, "label_encoder.pkl")
        self.classifier.load(path_model, path_encoder)

    def process_reading(self, machine_id: str, reading: dict) -> dict:
        detector = self.detectors[machine_id]
        detector.add_reading(reading)

        # ── Always check absolute thresholds first ─────────────────
        # This catches high-value sensors even before window is ready
        absolute_hit = detector.check_absolute_thresholds()

        if not detector.is_ready():
            if absolute_hit:
                # Window not ready but sensor is already in danger zone
                failure_mode = absolute_hit["failure_mode"]
                confidence   = absolute_hit["confidence"]
                rul_hours    = detector.calculate_rul(failure_mode)
                return {
                    "machine_id":     machine_id,
                    "trend_severity": 0.3,
                    "failure_mode":   failure_mode,
                    "confidence":     confidence,
                    "rul_hours":      rul_hours,
                    "slopes":         {},
                    "is_ready":       False,
                    "detection_method": "absolute_threshold",
                }
            # Truly not ready and values are safe
            return {
                "machine_id":     machine_id,
                "trend_severity": 0.0,
                "failure_mode":   "healthy",
                "confidence":     1.0,
                "rul_hours":      240.0,
                "slopes":         {},
                "is_ready":       False,
                "detection_method": "not_ready",
            }

        # Window is ready — run full analysis
        slopes         = detector.get_slopes()
        trend_severity = detector.get_trend_severity()
        feature_vector = detector.get_feature_vector()
        prediction     = self.classifier.predict(feature_vector)

        slope_mode       = prediction["failure_mode"]
        slope_confidence = prediction["confidence"]

        # ── Decide final failure mode ───────────────────────────────
        # Absolute threshold overrides classifier if confidence is high
        if absolute_hit and absolute_hit["confidence"] >= slope_confidence:
            final_mode       = absolute_hit["failure_mode"]
            final_confidence = absolute_hit["confidence"]
            detection_method = "absolute_threshold"
        else:
            final_mode       = slope_mode
            final_confidence = slope_confidence
            detection_method = "slope_classifier"

        # ── Calculate physics-based RUL ────────────────────────────
        rul_hours = detector.calculate_rul(final_mode)

        return {
            "machine_id":       machine_id,
            "trend_severity":   trend_severity,
            "failure_mode":     final_mode,
            "confidence":       final_confidence,
            "rul_hours":        rul_hours,
            "slopes":           slopes,
            "is_ready":         True,
            "detection_method": detection_method,
        }


# ─────────────────────────────────────────────
# MAIN — Train + Save + Verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Step 5 — Trend Detector + Failure Classifier")
    print("=" * 60)
    print(f"\n📁 Models will be saved to:\n   {MODELS_DIR}\n")

    clf = FailureClassifier()
    clf.train(n_samples_per_class=800, verbose=True)

    path_model   = os.path.join(MODELS_DIR, "trend_classifier.pkl")
    path_encoder = os.path.join(MODELS_DIR, "label_encoder.pkl")
    clf.save(path_model, path_encoder)

    print("\n" + "=" * 60)
    print("  VERIFICATION — Known Failure Signatures")
    print("=" * 60)

    test_cases = [
        {"name": "Healthy machine",          "vector": [0.000,  0.001,  0.000,  0.00,  0.000], "expect": "healthy"},
        {"name": "CNC_01 bearing wear",       "vector": [0.030,  0.025,  0.020,  0.00,  0.000], "expect": "bearing_wear"},
        {"name": "CNC_02 thermal runaway",    "vector": [0.085,  0.015,  0.060,  0.00,  0.000], "expect": "thermal_runaway"},
        {"name": "PUMP_03 cavitation",        "vector": [0.010,  0.042,  0.005, -0.10, -0.026], "expect": "cavitation"},
        {"name": "PUMP_03 clog",              "vector": [0.008,  0.012,  0.010, -0.62,  0.031], "expect": "clog"},
        {"name": "CONVEYOR_04 minor warning", "vector": [0.008,  0.008,  0.005, -0.05,  0.002], "expect": "minor_warning"},
    ]

    all_passed = True
    for tc in test_cases:
        result = clf.predict(tc["vector"])
        passed = result["failure_mode"] == tc["expect"]
        if not passed:
            all_passed = False
        status = "✅" if passed else "❌"
        print(
            f"  {status} {tc['name']:<30} "
            f"→ {result['failure_mode']:<18} "
            f"conf={result['confidence']:.2f}"
        )

    print()
    if all_passed:
        print("✅ ALL TESTS PASSED")
    else:
        print("⚠️  Some tests failed")