# agent/predictor_agent.py
"""
Predictor Agent
Responsibility:
  - Fetch /history/{machine_id} for all machines
  - Run linear regression on sensor trends
  - Predict time-to-failure per machine per sensor
  - Raise intelligent predictive alerts:
      "CNC_01 vibration will hit critical threshold in ~6.2 hours"
  - Refresh history every 10 minutes
  - Push PredictiveAlert into output queue for ActionAgent
  - Expose predictions via REST API for dashboard
"""
import sys
import os
import threading
import logging
import time
import requests
import numpy as np
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.config import (
    MACHINES,
    SERVER_BASE_URL,
    MACHINE_BASELINES,
    DEBOUNCE_SECONDS,
)

# ── Logger ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PredictorAgent] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("PredictorAgent")

# ── Sensor thresholds — values above these = critical failure zone ────────────
CRITICAL_THRESHOLDS = {
    "CNC_01":      {"temperature_C": 95.0,  "vibration_mm_s": 8.0,  "current_A": 20.0},
    "CNC_02":      {"temperature_C": 95.0,  "vibration_mm_s": 8.0,  "current_A": 20.0},
    "PUMP_03":     {"temperature_C": 80.0,  "vibration_mm_s": 6.0,  "current_A": 22.0},
    "CONVEYOR_04": {"temperature_C": 70.0,  "vibration_mm_s": 4.0,  "current_A": 14.0},
}

# ── Warning thresholds — values above these = warning zone ───────────────────
WARNING_THRESHOLDS = {
    "CNC_01":      {"temperature_C": 80.0,  "vibration_mm_s": 4.0,  "current_A": 17.0},
    "CNC_02":      {"temperature_C": 80.0,  "vibration_mm_s": 4.0,  "current_A": 17.0},
    "PUMP_03":     {"temperature_C": 65.0,  "vibration_mm_s": 4.0,  "current_A": 19.0},
    "CONVEYOR_04": {"temperature_C": 55.0,  "vibration_mm_s": 2.5,  "current_A": 11.0},
}

# ── Sensors to monitor for trend ─────────────────────────────────────────────
TREND_SENSORS = ["temperature_C", "vibration_mm_s", "current_A"]

# ── How many recent readings to use for short-term trend ─────────────────────
SHORT_WINDOW  = 120   # last 2 hours  (1 reading/min × 120)
MEDIUM_WINDOW = 720   # last 12 hours
LONG_WINDOW   = 2016  # last 7 days   (all history)

# ── Minimum R² for trend to be considered reliable ───────────────────────────
MIN_R2 = 0.25

# ── History refresh interval ─────────────────────────────────────────────────
HISTORY_REFRESH_SECONDS = 600   # 10 minutes


# ═════════════════════════════════════════════════════════════════════════════
# DATA CONTRACTS
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class SensorTrend:
    """Trend analysis result for one sensor on one machine."""
    machine_id:        str
    sensor:            str
    current_value:     float
    slope_per_hour:    float        # rate of change per hour
    r_squared:         float        # regression fit quality 0-1
    hours_to_warning:  Optional[float]   # None if already past or no trend
    hours_to_critical: Optional[float]
    is_degrading:      bool         # True if slope is consistently upward
    window_used:       str          # "short" | "medium" | "long"
    timestamp:         str          = ""


@dataclass
class MachinePrediction:
    """Full prediction for one machine — aggregates all sensor trends."""
    machine_id:           str
    timestamp:            str
    overall_risk_level:   str        # healthy | watch | warning | critical | emergency
    predicted_failure_hours: Optional[float]   # earliest failure horizon
    most_critical_sensor: Optional[str]
    confidence:           float       # 0-1 based on R² scores
    trends:               List[SensorTrend] = field(default_factory=list)
    alert_message:        str         = ""
    recommendation:       str         = ""
    is_stable:            bool        = True


# ═════════════════════════════════════════════════════════════════════════════
# HISTORY FETCHER
# ═════════════════════════════════════════════════════════════════════════════
class HistoryFetcher:
    """Fetches and caches historical readings from /history/{machine_id}."""

    def __init__(self):
        self._cache: Dict[str, List[dict]] = {}
        self._last_fetch: Dict[str, float] = {}
        self._lock = threading.Lock()

    def get(self, machine_id: str) -> List[dict]:
        """
        Return cached readings for machine_id.
        Refetches if cache is older than HISTORY_REFRESH_SECONDS.
        """
        now = time.time()
        last = self._last_fetch.get(machine_id, 0)

        if now - last > HISTORY_REFRESH_SECONDS:
            self._fetch(machine_id)

        with self._lock:
            return self._cache.get(machine_id, [])

    def _fetch(self, machine_id: str) -> None:
        url = f"{SERVER_BASE_URL}/history/{machine_id}"
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                data     = r.json()
                readings = data.get("readings", [])
                with self._lock:
                    self._cache[machine_id]      = readings
                    self._last_fetch[machine_id] = time.time()
                log.info(
                    "[%s] History fetched — %d readings",
                    machine_id, len(readings)
                )
            else:
                log.warning(
                    "[%s] History fetch failed — HTTP %d",
                    machine_id, r.status_code
                )
        except Exception as e:
            log.error("[%s] History fetch error: %s", machine_id, e)

    def prefetch_all(self) -> None:
        """Fetch all machines at startup in parallel."""
        threads = []
        for m in MACHINES:
            t = threading.Thread(
                target=self._fetch,
                args=(m,),
                daemon=True,
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        log.info("Prefetch complete for all machines.")


# ═════════════════════════════════════════════════════════════════════════════
# TREND ANALYSER
# ═════════════════════════════════════════════════════════════════════════════
class TrendAnalyser:
    """
    Runs linear regression on sensor time series.
    Returns slope (per hour), R², and time-to-threshold estimates.
    """

    @staticmethod
    def analyse(
        readings:  List[dict],
        sensor:    str,
        machine_id: str,
    ) -> Optional[SensorTrend]:
        """
        Analyse trend for one sensor across available history windows.
        Tries short window first (most recent), falls back to medium/long.
        """
        if not readings:
            return None

        # Extract values and convert timestamps to hours-since-start
        values     = []
        timestamps = []

        for r in readings:
            val = r.get(sensor)
            ts  = r.get("timestamp")
            if val is not None and ts is not None:
                try:
                    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    timestamps.append(dt.timestamp())
                    values.append(float(val))
                except Exception:
                    continue

        if len(values) < 10:
            return None

        values     = np.array(values)
        timestamps = np.array(timestamps)

        # Normalise timestamps to hours from first reading
        t_hours = (timestamps - timestamps[0]) / 3600.0

        # Try windows from shortest to longest — use best R²
        windows = [
            ("short",  SHORT_WINDOW),
            ("medium", MEDIUM_WINDOW),
            ("long",   LONG_WINDOW),
        ]

        best_trend = None
        best_r2    = -1.0

        for window_name, window_size in windows:
            if len(values) < window_size:
                window_size = len(values)

            t_win = t_hours[-window_size:]
            v_win = values[-window_size:]

            if len(t_win) < 5:
                continue

            slope, intercept, r2 = TrendAnalyser._linear_regression(t_win, v_win)

            if r2 > best_r2:
                best_r2       = r2
                current_value = float(v_win[-1])
                t_now         = float(t_win[-1])

                # Time to warning threshold
                warn_thresh = WARNING_THRESHOLDS.get(machine_id, {}).get(sensor)
                crit_thresh = CRITICAL_THRESHOLDS.get(machine_id, {}).get(sensor)

                h_to_warn = TrendAnalyser._hours_to_threshold(
                    current_value, slope, warn_thresh
                )
                h_to_crit = TrendAnalyser._hours_to_threshold(
                    current_value, slope, crit_thresh
                )

                is_degrading = (
                    slope > 0.001 and r2 >= MIN_R2
                )

                best_trend = SensorTrend(
                    machine_id        = machine_id,
                    sensor            = sensor,
                    current_value     = round(current_value, 3),
                    slope_per_hour    = round(slope, 6),
                    r_squared         = round(r2, 4),
                    hours_to_warning  = round(h_to_warn,  2) if h_to_warn  is not None else None,
                    hours_to_critical = round(h_to_crit, 2) if h_to_crit is not None else None,
                    is_degrading      = is_degrading,
                    window_used       = window_name,
                    timestamp         = datetime.now(timezone.utc).isoformat(),
                )

        return best_trend

    @staticmethod
    def _linear_regression(
        t: np.ndarray,
        v: np.ndarray,
    ):
        """
        Simple least-squares linear regression.
        Returns (slope, intercept, r_squared).
        """
        n     = len(t)
        t_mean = t.mean()
        v_mean = v.mean()

        ss_xy = np.sum((t - t_mean) * (v - v_mean))
        ss_xx = np.sum((t - t_mean) ** 2)

        if ss_xx == 0:
            return 0.0, v_mean, 0.0

        slope     = ss_xy / ss_xx
        intercept = v_mean - slope * t_mean

        # R²
        v_pred  = slope * t + intercept
        ss_res  = np.sum((v - v_pred) ** 2)
        ss_tot  = np.sum((v - v_mean) ** 2)
        r2      = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        return float(slope), float(intercept), float(max(0.0, r2))

    @staticmethod
    def _hours_to_threshold(
        current: float,
        slope:   float,
        threshold: Optional[float],
    ) -> Optional[float]:
        """
        Given current value and slope (per hour),
        estimate how many hours until threshold is reached.
        Returns None if already past threshold, slope is ≤ 0, or no threshold.
        """
        if threshold is None:
            return None
        if current >= threshold:
            return None     # already at or past threshold
        if slope <= 0:
            return None     # not trending toward threshold
        hours = (threshold - current) / slope
        if hours < 0 or hours > 999:
            return None
        return hours


# ═════════════════════════════════════════════════════════════════════════════
# FAILURE HORIZON PREDICTOR
# ═════════════════════════════════════════════════════════════════════════════
class FailureHorizonPredictor:
    """
    Combines all sensor trends for one machine into a single prediction.
    Determines overall risk and earliest predicted failure time.
    """

    @staticmethod
    def predict(
        machine_id: str,
        trends:     List[SensorTrend],
    ) -> MachinePrediction:

        ts = datetime.now(timezone.utc).isoformat()

        if not trends:
            return MachinePrediction(
                machine_id           = machine_id,
                timestamp            = ts,
                overall_risk_level   = "healthy",
                predicted_failure_hours = None,
                most_critical_sensor = None,
                confidence           = 0.0,
                trends               = [],
                alert_message        = f"{machine_id} — insufficient trend data",
                recommendation       = "Continue monitoring.",
                is_stable            = True,
            )

        # ── Find earliest critical horizon ───────────────────────────────────
        earliest_hours  = None
        critical_sensor = None

        for trend in trends:
            if trend.hours_to_critical is not None:
                if earliest_hours is None or trend.hours_to_critical < earliest_hours:
                    earliest_hours  = trend.hours_to_critical
                    critical_sensor = trend.sensor

        # ── Find earliest warning horizon ─────────────────────────────────────
        earliest_warn        = None
        warning_sensor       = None

        for trend in trends:
            if trend.hours_to_warning is not None:
                if earliest_warn is None or trend.hours_to_warning < earliest_warn:
                    earliest_warn  = trend.hours_to_warning
                    warning_sensor = trend.sensor

        # ── Determine risk level ──────────────────────────────────────────────
        degrading_count = sum(1 for t in trends if t.is_degrading)
        avg_r2          = np.mean([t.r_squared for t in trends]) if trends else 0.0
        confidence      = round(float(avg_r2), 3)

        if earliest_hours is not None:
            if earliest_hours <= 2:
                risk_level = "emergency"
            elif earliest_hours <= 8:
                risk_level = "critical"
            elif earliest_hours <= 24:
                risk_level = "warning"
            else:
                risk_level = "watch"
        elif earliest_warn is not None:
            if earliest_warn <= 4:
                risk_level = "warning"
            else:
                risk_level = "watch"
        elif degrading_count >= 2:
            risk_level = "watch"
        else:
            risk_level = "healthy"

        is_stable = (risk_level in ("healthy",) and degrading_count == 0)

        # ── Build human-readable alert message ───────────────────────────────
        alert_message, recommendation = FailureHorizonPredictor._build_message(
            machine_id      = machine_id,
            risk_level      = risk_level,
            earliest_hours  = earliest_hours,
            critical_sensor = critical_sensor,
            earliest_warn   = earliest_warn,
            warning_sensor  = warning_sensor,
            degrading_count = degrading_count,
            trends          = trends,
            confidence      = confidence,
        )

        return MachinePrediction(
            machine_id              = machine_id,
            timestamp               = ts,
            overall_risk_level      = risk_level,
            predicted_failure_hours = round(earliest_hours, 2) if earliest_hours else None,
            most_critical_sensor    = critical_sensor or warning_sensor,
            confidence              = confidence,
            trends                  = trends,
            alert_message           = alert_message,
            recommendation          = recommendation,
            is_stable               = is_stable,
        )

    @staticmethod
    def _build_message(
        machine_id:      str,
        risk_level:      str,
        earliest_hours:  Optional[float],
        critical_sensor: Optional[str],
        earliest_warn:   Optional[float],
        warning_sensor:  Optional[str],
        degrading_count: int,
        trends:          List[SensorTrend],
        confidence:      float,
    ):
        sensor_labels = {
            "temperature_C":  "temperature",
            "vibration_mm_s": "vibration",
            "current_A":      "current draw",
        }

        if earliest_hours is not None and critical_sensor is not None:
            label = sensor_labels.get(critical_sensor, critical_sensor)
            # Find the trend object for this sensor
            trend = next((t for t in trends if t.sensor == critical_sensor), None)
            slope_str = ""
            if trend:
                slope_str = (
                    f" (rising at {abs(trend.slope_per_hour):.3f} units/hour)"
                )

            alert = (
                f"{machine_id} — PREDICTED FAILURE in {earliest_hours:.1f} hours. "
                f"{label.capitalize()} is trending toward critical threshold{slope_str}. "
                f"Confidence: {confidence*100:.0f}%."
            )

            if earliest_hours <= 2:
                rec = (
                    f"IMMEDIATE ACTION REQUIRED — schedule emergency maintenance "
                    f"for {machine_id} within the next hour. "
                    f"Check {label} system first."
                )
            elif earliest_hours <= 8:
                rec = (
                    f"Schedule maintenance for {machine_id} within {earliest_hours:.0f} hours. "
                    f"Inspect {label} subsystem. Prepare replacement parts."
                )
            else:
                rec = (
                    f"Plan maintenance for {machine_id} within {earliest_hours:.0f} hours. "
                    f"Monitor {label} closely. Increase inspection frequency."
                )

        elif earliest_warn is not None and warning_sensor is not None:
            label = sensor_labels.get(warning_sensor, warning_sensor)
            alert = (
                f"{machine_id} — {label.capitalize()} approaching WARNING threshold "
                f"in {earliest_warn:.1f} hours. Early degradation detected."
            )
            rec = (
                f"Schedule preventive inspection for {machine_id} within "
                f"{earliest_warn:.0f} hours. Focus on {label} subsystem."
            )

        elif degrading_count >= 2:
            degrading = [
                sensor_labels.get(t.sensor, t.sensor)
                for t in trends if t.is_degrading
            ]
            alert = (
                f"{machine_id} — {degrading_count} sensors showing gradual degradation: "
                f"{', '.join(degrading)}. No immediate failure predicted but trend is worsening."
            )
            rec = (
                f"Increase monitoring frequency for {machine_id}. "
                f"Schedule routine inspection within 48 hours."
            )

        else:
            alert = f"{machine_id} — All sensors stable. No failure predicted."
            rec   = "Continue normal operations and scheduled maintenance."

        return alert, rec


# ═════════════════════════════════════════════════════════════════════════════
# PREDICTOR AGENT
# ═════════════════════════════════════════════════════════════════════════════
class PredictorAgent:
    """
    Main agent class.
    Runs analysis loop every 5 minutes.
    Pushes MachinePrediction to output queue.
    Exposes latest predictions via get_predictions() for REST API.
    """

    def __init__(self, output_queue=None, analysis_interval: int = 300):
        """
        output_queue     : optional queue to push MachinePrediction objects
                           (can be the same explainer_queue or a new one)
        analysis_interval: seconds between full re-analysis cycles (default 5 min)
        """
        self.output_queue      = output_queue
        self.analysis_interval = analysis_interval

        self._fetcher   = HistoryFetcher()
        self._analyser  = TrendAnalyser()
        self._predictor = FailureHorizonPredictor()

        # Latest predictions — keyed by machine_id
        self._predictions: Dict[str, MachinePrediction] = {}
        self._predictions_lock = threading.Lock()

        # Debounce — only re-alert if enough time has passed
        self._last_alert_time: Dict[str, float] = {m: 0.0 for m in MACHINES}

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        log.info("PredictorAgent initialised.")

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def start(self) -> None:
        # Prefetch history immediately at startup
        log.info("Prefetching history for all machines...")
        self._fetcher.prefetch_all()

        # Run first analysis immediately
        self._run_analysis()

        # Start background loop
        self._thread = threading.Thread(
            target=self._loop,
            name="PredictorAgent",
            daemon=True,
        )
        self._thread.start()
        log.info("PredictorAgent started — analysis every %ds.", self.analysis_interval)

    def stop(self) -> None:
        self._stop_event.set()
        log.info("PredictorAgent stopped.")

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Public API — called by Flask routes ───────────────────────────────────
    def get_predictions(self) -> Dict[str, dict]:
        """Return latest predictions for all machines as dicts."""
        with self._predictions_lock:
            return {
                mid: self._prediction_to_dict(pred)
                for mid, pred in self._predictions.items()
            }

    def get_prediction(self, machine_id: str) -> Optional[dict]:
        """Return latest prediction for one machine."""
        with self._predictions_lock:
            pred = self._predictions.get(machine_id)
            return self._prediction_to_dict(pred) if pred else None

    # ── Main loop ─────────────────────────────────────────────────────────────
    def _loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.analysis_interval)
            if not self._stop_event.is_set():
                self._run_analysis()

    # ── Core analysis ─────────────────────────────────────────────────────────
    def _run_analysis(self) -> None:
        log.info("Running predictive analysis for all machines...")

        for machine_id in MACHINES:
            try:
                self._analyse_machine(machine_id)
            except Exception as e:
                log.error("[%s] Analysis error: %s", machine_id, e, exc_info=True)

        log.info("Predictive analysis complete.")

    def _analyse_machine(self, machine_id: str) -> None:
        # 1. Get history
        readings = self._fetcher.get(machine_id)
        if not readings:
            log.warning("[%s] No history available.", machine_id)
            return

        # 2. Analyse each sensor trend
        trends = []
        for sensor in TREND_SENSORS:
            trend = TrendAnalyser.analyse(readings, sensor, machine_id)
            if trend is not None:
                trends.append(trend)
                if trend.is_degrading:
                    log.info(
                        "[%s] %s degrading — slope=%.4f/h  R²=%.3f  "
                        "→warning=%.1fh  →critical=%s",
                        machine_id,
                        sensor,
                        trend.slope_per_hour,
                        trend.r_squared,
                        trend.hours_to_warning  or -1,
                        f"{trend.hours_to_critical:.1f}h" if trend.hours_to_critical else "N/A",
                    )

        # 3. Build machine prediction
        prediction = FailureHorizonPredictor.predict(machine_id, trends)

        # 4. Store prediction
        with self._predictions_lock:
            self._predictions[machine_id] = prediction

        # 5. Log summary
        log.info(
            "[%s] Prediction → risk=%-10s  failure_in=%s  sensor=%s  confidence=%.0f%%",
            machine_id,
            prediction.overall_risk_level,
            f"{prediction.predicted_failure_hours:.1f}h"
            if prediction.predicted_failure_hours else "N/A",
            prediction.most_critical_sensor or "none",
            prediction.confidence * 100,
        )

        # 6. Push to output queue (with debounce)
        if self.output_queue is not None:
            self._maybe_push(prediction)

    def _maybe_push(self, prediction: MachinePrediction) -> None:
        """Only push alert if risk level warrants it and debounce has passed."""
        if prediction.overall_risk_level in ("healthy",):
            return

        now  = time.time()
        last = self._last_alert_time.get(prediction.machine_id, 0)

        # Debounce: emergency=5min, critical=15min, warning=30min, watch=60min
        debounce = {
            "emergency": 300,
            "critical":  900,
            "warning":   1800,
            "watch":     3600,
        }.get(prediction.overall_risk_level, 1800)

        if now - last < debounce:
            return

        self._last_alert_time[prediction.machine_id] = now

        try:
            self.output_queue.put_nowait(prediction)
            log.info(
                "[%s] Predictive alert pushed — %s",
                prediction.machine_id,
                prediction.alert_message[:80],
            )
        except Exception as e:
            log.warning("[%s] Output queue full: %s", prediction.machine_id, e)

    # ── Serialisation helper ──────────────────────────────────────────────────
    @staticmethod
    def _prediction_to_dict(pred: MachinePrediction) -> dict:
        if pred is None:
            return {}
        return {
            "machine_id":               pred.machine_id,
            "timestamp":                pred.timestamp,
            "overall_risk_level":       pred.overall_risk_level,
            "predicted_failure_hours":  pred.predicted_failure_hours,
            "most_critical_sensor":     pred.most_critical_sensor,
            "confidence":               pred.confidence,
            "is_stable":                pred.is_stable,
            "alert_message":            pred.alert_message,
            "recommendation":           pred.recommendation,
            "trends": [
                {
                    "sensor":             t.sensor,
                    "current_value":      t.current_value,
                    "slope_per_hour":     t.slope_per_hour,
                    "r_squared":          t.r_squared,
                    "hours_to_warning":   t.hours_to_warning,
                    "hours_to_critical":  t.hours_to_critical,
                    "is_degrading":       t.is_degrading,
                    "window_used":        t.window_used,
                }
                for t in pred.trends
            ],
        }