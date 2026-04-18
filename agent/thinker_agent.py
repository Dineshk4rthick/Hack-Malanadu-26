# agent/thinker_agent.py
"""
Thinker Agent — Step 7
Responsibility:
  - Consume SensorReading objects from Sensor Agent queue
  - Run TrendAndClassifierPredictor for failure mode + RUL
  - Compute composite risk score (5 components, weighted)
  - EWMA smoothing on anomaly score per machine
  - Confirmation window (3/5) before raising alert
  - 5-min debounce per machine
  - +15 threshold bonus for CONVEYOR_04 (prevent false alarms)
  - Push ThinkerDecision into output queue for Explainer Agent
"""
import sys
import os
import math
import queue
import threading
import logging
from datetime import datetime, timezone
from collections import deque
from typing import Optional, Dict, List

# ── Path fix ──────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.config import (
    MACHINES,
    SENSOR_FIELDS,
    MACHINE_BASELINES,
    BASELINE_STD,
    RISK_WEIGHTS,
    RISK_LEVELS,
    CONFIRMATION_WINDOW,
    CONFIRMATION_REQUIRED,
    DEBOUNCE_SECONDS,
    CONVEYOR_THRESHOLD_BONUS,
    IF_ANOMALY_THRESHOLD,
    ALERT_PRIORITY,
    SHUTDOWN_RUL_THRESHOLD,
)
from shared.contracts import (
    SensorReading,
    ThinkerDecision,
)
from ml.trend_and_classifier import TrendAndClassifierPredictor

# ── Logger ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ThinkerAgent] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ThinkerAgent")


# ═════════════════════════════════════════════════════════════════════════════
# EWMA SMOOTHER — per machine, per metric
# ═════════════════════════════════════════════════════════════════════════════
class _EWMASmoother:
    """
    Exponentially Weighted Moving Average.
    alpha = 0.3 → fairly smooth (weights recent readings more)
    """

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self._state: Dict[str, float] = {}

    def update(self, key: str, value: float) -> float:
        if key not in self._state:
            self._state[key] = value
        else:
            self._state[key] = (
                self.alpha * value + (1 - self.alpha) * self._state[key]
            )
        return self._state[key]

    def get(self, key: str, default: float = 0.0) -> float:
        return self._state.get(key, default)


# ═════════════════════════════════════════════════════════════════════════════
# RISK SCORER
# ═════════════════════════════════════════════════════════════════════════════
def _baseline_deviation_score(machine_id: str, reading: SensorReading) -> float:
    """
    Compute normalised baseline deviation across all 5 sensors.
    Returns 0-1 where 1 = extreme deviation from normal.
    """
    baseline = MACHINE_BASELINES.get(machine_id, {})
    std      = BASELINE_STD
    deviations = []

    for field in SENSOR_FIELDS:
        val  = getattr(reading, field, None)
        base = baseline.get(field)
        s    = std.get(field, 1.0)
        if val is not None and base is not None:
            z = abs(val - base) / s
            deviations.append(z)

    if not deviations:
        return 0.0

    mean_z = sum(deviations) / len(deviations)
    # Sigmoid-style clamp: z=2 → ~0.5, z=4 → ~0.9
    score = mean_z / (mean_z + 2.0)
    return round(min(score, 1.0), 4)


def _multi_sensor_correlation_score(reading: SensorReading) -> float:
    """
    Simple heuristic: if BOTH temperature AND vibration are elevated
    relative to each other that signals compounding failure.
    Returns 0-1.
    """
    temp = reading.temperature_C
    vib  = reading.vibration_mm_s
    curr = reading.current_A

    # Normalised ratios (rough thresholds from machine specs)
    temp_flag = 1 if temp > 75  else 0
    vib_flag  = 1 if vib  > 3.5 else 0
    curr_flag = 1 if curr > 18  else 0

    flags = temp_flag + vib_flag + curr_flag
    return round(flags / 3.0, 4)


def _persistence_score(confirmation_window: List[bool]) -> float:
    """
    Fraction of recent readings that were anomalous.
    Returns 0-1.
    """
    if not confirmation_window:
        return 0.0
    return round(sum(confirmation_window) / len(confirmation_window), 4)


def compute_risk_score(
    machine_id:       str,
    reading:          SensorReading,
    smoothed_anomaly: float,
    trend_severity:   float,
    confirmation_win: List[bool],
) -> tuple:
    """
    Composite risk score 0-100 using 5 weighted components.

    Returns
    -------
    risk_score : float  (0-100)
    components : dict   (individual 0-1 scores for dashboard)
    """
    w = RISK_WEIGHTS

    c_anomaly     = smoothed_anomaly
    c_trend       = min(trend_severity, 1.0)
    c_deviation   = _baseline_deviation_score(machine_id, reading)
    c_correlation = _multi_sensor_correlation_score(reading)
    c_persistence = _persistence_score(confirmation_win)

    raw = (
        w["anomaly_score"]            * c_anomaly     +
        w["trend_severity"]           * c_trend       +
        w["baseline_deviation"]       * c_deviation   +
        w["multi_sensor_correlation"] * c_correlation +
        w["persistence"]              * c_persistence
    )

    # Scale 0-1 → 0-100
    risk_score = round(min(raw * 100, 100.0), 2)

    components = {
        "anomaly_component":     round(c_anomaly,     4),
        "trend_component":       round(c_trend,       4),
        "deviation_component":   round(c_deviation,   4),
        "correlation_component": round(c_correlation, 4),
        "persistence_component": round(c_persistence, 4),
    }

    return risk_score, components


def score_to_level(risk_score: float, machine_id: str) -> str:
    """
    Map 0-100 score to risk level string.
    CONVEYOR_04 gets +15 bonus on each threshold (harder to trigger).
    """
    bonus = CONVEYOR_THRESHOLD_BONUS if machine_id == "CONVEYOR_04" else 0

    for level, (lo, hi) in RISK_LEVELS.items():
        if (lo + bonus) <= risk_score <= (hi + bonus):
            return level

    # If CONVEYOR_04 score is below boosted healthy range → still healthy
    if machine_id == "CONVEYOR_04" and risk_score <= 20:
        return "healthy"

    # Fallback
    if risk_score > 80:
        return "emergency"
    return "healthy"


# ═════════════════════════════════════════════════════════════════════════════
# PER-MACHINE STATE
# ═════════════════════════════════════════════════════════════════════════════
class _MachineContext:
    """All mutable state for one machine inside Thinker Agent."""

    def __init__(self, machine_id: str):
        self.machine_id = machine_id
        self.smoother   = _EWMASmoother(alpha=0.3)

        # Confirmation window — stores True/False per reading
        self.conf_window: deque = deque(maxlen=CONFIRMATION_WINDOW)

        # Debounce — timestamp of last alert raised
        self.last_alert_time: Optional[datetime] = None

        # Reading counter
        self.count = 0

    def is_debounced(self) -> bool:
        """True if we are still within the debounce cooldown."""
        if self.last_alert_time is None:
            return False
        elapsed = (
            datetime.now(timezone.utc) - self.last_alert_time
        ).total_seconds()
        return elapsed < DEBOUNCE_SECONDS

    def record_alert(self) -> None:
        self.last_alert_time = datetime.now(timezone.utc)

    def confirmation_passed(self) -> bool:
        """True if >= CONFIRMATION_REQUIRED of last CONFIRMATION_WINDOW readings anomalous."""
        if len(self.conf_window) < CONFIRMATION_WINDOW:
            return False
        return sum(self.conf_window) >= CONFIRMATION_REQUIRED


# ═════════════════════════════════════════════════════════════════════════════
# THINKER AGENT
# ═════════════════════════════════════════════════════════════════════════════
class ThinkerAgent:
    """
    Consumes SensorReading from Sensor Agent queue.
    Produces ThinkerDecision into output queue for Explainer Agent.

    Usage
    ─────
        sensor  = SensorAgent()
        sensor.start()

        thinker = ThinkerAgent(sensor_queue=sensor.queue)
        thinker.start()

        while True:
            decision = thinker.queue.get()
            process(decision)
    """

    def __init__(
        self,
        sensor_queue: queue.Queue,
        max_out_size: int = 200,
    ):
        # ── Queues ────────────────────────────────────────────────────────────
        # input  — receives SensorReading objects FROM SensorAgent
        self.in_queue: queue.Queue = sensor_queue

        # output — sends ThinkerDecision objects TO ExplainerAgent
        # Exposed as self.queue so callers do:  thinker.queue.get()
        self.queue: queue.Queue = queue.Queue(maxsize=max_out_size)

        # ── Thread control ────────────────────────────────────────────────────
        self._stop   = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # ── Per-machine context (state) ───────────────────────────────────────
        self._ctx: Dict[str, _MachineContext] = {
            m: _MachineContext(m) for m in MACHINES
        }

        # ── Load ML model once ────────────────────────────────────────────────
        self._predictor = TrendAndClassifierPredictor()
        self._predictor.load_classifier()
        log.info("TrendAndClassifierPredictor loaded.")

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run,
            name="thinker-main",
            daemon=True,
        )
        self._thread.start()
        log.info("Thinker Agent started.")

    def stop(self) -> None:
        self._stop.set()

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Main loop ─────────────────────────────────────────────────────────────
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                reading: SensorReading = self.in_queue.get(timeout=2.0)
                decision = self._process(reading)
                if decision is not None:
                    try:
                        self.queue.put_nowait(decision)
                    except queue.Full:
                        # Drop oldest to make room
                        try:
                            self.queue.get_nowait()
                        except queue.Empty:
                            pass
                        self.queue.put_nowait(decision)
            except queue.Empty:
                continue
            except Exception as e:
                log.error("Thinker loop error: %s", e, exc_info=True)

        log.info("Thinker Agent stopped.")

    # ── Per-reading processing ────────────────────────────────────────────────
    def _process(self, reading: SensorReading) -> Optional[ThinkerDecision]:
        mid = reading.machine_id
        ctx = self._ctx.get(mid)

        if ctx is None:
            log.warning("Unknown machine_id: %s", mid)
            return None

        ctx.count += 1

        # ── 1. EWMA smooth the anomaly score ──────────────────────────────────
        smoothed = ctx.smoother.update(
            f"{mid}_anomaly", reading.anomaly_score
        )

        # ── 2. Update confirmation window ─────────────────────────────────────
        is_anomalous = smoothed > IF_ANOMALY_THRESHOLD
        ctx.conf_window.append(is_anomalous)

        # ── 3. Run Trend + Classifier ─────────────────────────────────────────
        try:
            reading_dict = reading.to_dict()
            reading_dict["pressure_bar"] = reading.pressure_bar
            ml_result = self._predictor.process_reading(mid, reading_dict)

            failure_mode   = ml_result.get("failure_mode",  "healthy")
            rul_hours      = ml_result.get("rul_hours",      999.0)
            confidence     = ml_result.get("confidence",     0.0)
            trend_severity = ml_result.get("trend_severity", 0.0)

        except Exception as e:
            log.warning("[%s] ML prediction failed: %s", mid, e)
            failure_mode   = "healthy"
            rul_hours      = 999.0
            confidence     = 0.0
            trend_severity = 0.0

        # ── 4. Compute composite risk score ───────────────────────────────────
        risk_score, components = compute_risk_score(
            machine_id       = mid,
            reading          = reading,
            smoothed_anomaly = smoothed,
            trend_severity   = trend_severity,
            confirmation_win = list(ctx.conf_window),
        )
        risk_level = score_to_level(risk_score, mid)

        # ── 5. Confirmation + debounce check ──────────────────────────────────
        confirmed          = ctx.confirmation_passed()
        suppression_reason = None

        if risk_level in ("warning", "critical", "emergency"):
            if not confirmed:
                suppression_reason = (
                    f"Confirmation window not met "
                    f"({sum(ctx.conf_window)}/{CONFIRMATION_REQUIRED} anomalous)"
                )
            elif ctx.is_debounced():
                suppression_reason = (
                    f"Debounce active — last alert was within "
                    f"{DEBOUNCE_SECONDS}s"
                )
            else:
                # Valid alert — record debounce timestamp
                ctx.record_alert()

        # ── 6. Build ThinkerDecision ──────────────────────────────────────────
        decision = ThinkerDecision(
            machine_id            = mid,
            timestamp             = reading.timestamp,
            risk_score            = risk_score,
            risk_level            = risk_level,
            failure_mode          = failure_mode,
            rul_hours             = rul_hours,
            confidence            = confidence,
            trend_severity        = trend_severity,
            anomaly_score         = smoothed,
            anomaly_component     = components["anomaly_component"],
            trend_component       = components["trend_component"],
            deviation_component   = components["deviation_component"],
            correlation_component = components["correlation_component"],
            persistence_component = components["persistence_component"],
            confirmed             = confirmed,
            is_confirmed          = confirmed,
            suppression_reason    = suppression_reason,
            raw_reading           = reading,
        )

        # ── 7. Logging ────────────────────────────────────────────────────────
        if ctx.count % 30 == 0 or risk_level not in ("healthy", "watch"):
            suppressed_tag = (
                f" [SUPPRESSED: {suppression_reason}]"
                if suppression_reason else ""
            )
            log.info(
                "[%s] #%d  risk=%5.1f (%s)  mode=%-16s  RUL=%5.1fh  "
                "anomaly=%.3f  trend=%.3f%s",
                mid, ctx.count, risk_score, risk_level,
                failure_mode, rul_hours,
                smoothed, trend_severity,
                suppressed_tag,
            )

        return decision


# ═════════════════════════════════════════════════════════════════════════════
# STANDALONE SMOKE TEST
# Run: python agent/thinker_agent.py
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import signal
    from agent.sensor_agent import SensorAgent

    sensor = SensorAgent()
    sensor.start()

    thinker = ThinkerAgent(sensor_queue=sensor.queue)
    thinker.start()

    stop_flag = threading.Event()
    counts: Dict[str, int] = {m: 0 for m in MACHINES}

    def _sigint(sig, frame):
        print("\n[main] Ctrl-C — stopping ...")
        stop_flag.set()
        sensor.stop()
        thinker.stop()

    signal.signal(signal.SIGINT, _sigint)
    print("Thinker running ... press Ctrl-C to stop\n")

    while not stop_flag.is_set():
        try:
            decision: ThinkerDecision = thinker.queue.get(timeout=2.0)
            counts[decision.machine_id] += 1
            c = counts[decision.machine_id]

            # Print first 3 and every 30 readings per machine
            if c <= 3 or c % 30 == 0:
                print(
                    f"  [{decision.machine_id}] #{c:4d}  "
                    f"risk={decision.risk_score:5.1f} ({decision.risk_level:<9})  "
                    f"mode={decision.failure_mode:<16}  "
                    f"RUL={decision.rul_hours:6.1f}h  "
                    f"confirmed={decision.confirmed}  "
                    f"suppressed={'YES' if decision.suppression_reason else 'no'}"
                )
        except queue.Empty:
            continue

    print("\n[main] Totals:", counts)