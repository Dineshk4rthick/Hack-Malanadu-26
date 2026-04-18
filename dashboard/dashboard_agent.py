# dashboard/dashboard_agent.py
import queue
import threading
import time
import logging
import json
from datetime import datetime
from typing import Dict, List, Optional
from flask import Flask, Response, render_template, jsonify, request
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.contracts import (
    AlertAction,
    ThinkerDecision,
    MachineState,
    Explanation,
)
from shared.config import MACHINES

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [Dashboard] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Dashboard")

# ─────────────────────────────────────────────
# Stabilisation Constants
# ─────────────────────────────────────────────
ALPHA          = 0.18   # EWMA weight for risk score
MIN_CONFIDENCE = 0.55   # ignore failure mode below this confidence
CONFIRM_COUNT  = 3      # consecutive readings to confirm level/mode
HYSTERESIS     = 5      # points below threshold before downgrading
RUL_ALPHA      = 0.10   # EWMA weight for RUL — very slow

LEVEL_ORDER = ["healthy", "watch", "warning", "critical", "emergency"]

# ─────────────────────────────────────────────
# Flask App
# ─────────────────────────────────────────────
app = Flask(__name__, template_folder="templates")

# ─────────────────────────────────────────────
# Global State
# ─────────────────────────────────────────────
machine_states: Dict[str, MachineState] = {
    m: MachineState(machine_id=m) for m in MACHINES
}
alert_log:   List[dict]        = []
sse_clients: List[queue.Queue] = []
state_lock   = threading.Lock()

# PredictorAgent reference — set by run_dashboard
_predictor_agent = None

# ─────────────────────────────────────────────
# DashboardAgent Class
# ─────────────────────────────────────────────
class DashboardAgent:
    """
    Consumes:
        action_queue   -> AlertAction     (from ActionAgent)
        thinker_queue  -> ThinkerDecision (from ThinkerAgent)
    Updates MachineState and pushes SSE events to browser.
    """

    def __init__(
        self,
        action_queue:  queue.Queue,
        thinker_queue: queue.Queue,
    ):
        self.action_queue  = action_queue
        self.thinker_queue = thinker_queue
        self._stop_event   = threading.Event()

        # ── Per-machine stabilisation buffers ──────────────────────
        self._smoothed_score: Dict[str, float] = {}
        self._smoothed_rul:   Dict[str, float] = {}
        self._level_buffer:   Dict[str, List[str]] = {m: [] for m in MACHINES}
        self._mode_buffer:    Dict[str, List[str]] = {m: [] for m in MACHINES}
        self._confirmed_level: Dict[str, str] = {m: "healthy" for m in MACHINES}
        self._confirmed_mode:  Dict[str, str] = {m: "healthy" for m in MACHINES}

        # ── Per-machine last explanation text ──────────────────────
        self._last_explanation: Dict[str, str] = {m: "" for m in MACHINES}

        self._action_thread = threading.Thread(
            target=self._consume_actions,
            name="Dashboard-Actions",
            daemon=True,
        )
        self._thinker_thread = threading.Thread(
            target=self._consume_thinker,
            name="Dashboard-Thinker",
            daemon=True,
        )
        self._sse_broadcast_thread = threading.Thread(
            target=self._broadcast_loop,
            name="Dashboard-Broadcast",
            daemon=True,
        )
        log.info("DashboardAgent initialised.")

    # ── Control ───────────────────────────────
    def start(self):
        self._action_thread.start()
        self._thinker_thread.start()
        self._sse_broadcast_thread.start()
        log.info("DashboardAgent started.")

    def stop(self):
        self._stop_event.set()
        log.info("DashboardAgent stopped.")

    # ── Stabilisation Helpers ──────────────────

    def _ewma_score(self, mid: str, raw: float) -> float:
        """EWMA on risk score — smooths out noisy spikes."""
        prev     = self._smoothed_score.get(mid, raw)
        smoothed = (1 - ALPHA) * prev + ALPHA * raw
        self._smoothed_score[mid] = smoothed
        return round(smoothed, 1)

    def _ewma_rul(self, mid: str, raw: Optional[float]) -> Optional[float]:
        """
        EWMA on RUL — additionally enforces RUL never increases.
        A machine cannot spontaneously recover remaining useful life.
        """
        if raw is None:
            return self._smoothed_rul.get(mid)
        prev     = self._smoothed_rul.get(mid, raw)
        smoothed = (1 - RUL_ALPHA) * prev + RUL_ALPHA * raw
        # Never allow RUL to increase
        smoothed = min(smoothed, prev)
        self._smoothed_rul[mid] = smoothed
        return round(smoothed, 1)

    def _stable_level(self, mid: str, new_level: str, score: float) -> str:
        """
        Confirmation window + hysteresis for risk level badge.
        Upgrade immediately after CONFIRM_COUNT identical readings.
        Downgrade only if score is HYSTERESIS points below threshold.
        """
        buf = self._level_buffer[mid]
        buf.append(new_level)
        if len(buf) > CONFIRM_COUNT:
            buf.pop(0)

        current = self._confirmed_level[mid]

        if len(buf) == CONFIRM_COUNT and len(set(buf)) == 1:
            candidate = buf[0]
            curr_idx  = LEVEL_ORDER.index(current)
            cand_idx  = LEVEL_ORDER.index(candidate)

            if cand_idx > curr_idx:
                # Upgrading — always accept
                self._confirmed_level[mid] = candidate
            elif cand_idx < curr_idx:
                # Downgrading — only if score is well below threshold
                from shared.config import RISK_LEVELS
                lower_bound = RISK_LEVELS[current][0]
                if score < (lower_bound - HYSTERESIS):
                    self._confirmed_level[mid] = candidate

        return self._confirmed_level[mid]

    def _stable_mode(self, mid: str, new_mode: str, confidence: float) -> str:
        """
        Confirmation window for failure mode.
        Requires CONFIRM_COUNT consecutive identical modes.
        Ignores readings below MIN_CONFIDENCE.
        """
        if confidence < MIN_CONFIDENCE:
            return self._confirmed_mode[mid]

        buf = self._mode_buffer[mid]
        buf.append(new_mode)
        if len(buf) > CONFIRM_COUNT:
            buf.pop(0)

        if len(buf) == CONFIRM_COUNT and len(set(buf)) == 1:
            self._confirmed_mode[mid] = buf[0]

        return self._confirmed_mode[mid]

    # ── Consume ActionAgent output ─────────────
    def _consume_actions(self):
        while not self._stop_event.is_set():
            try:
                action: AlertAction = self.action_queue.get(timeout=1.0)
                mid = action.machine_id

                with state_lock:
                    state = machine_states[mid]

                    # Risk score — EWMA smoothed
                    state.risk_score  = self._ewma_score(mid, action.risk_score)
                    state.risk_level  = action.risk_level
                    state.last_updated = action.timestamp
                    state.last_alert   = action.timestamp
                    state.alert_count += 1
                    state.failure_mode = action.explanation.failure_mode

                    # RUL — EWMA + never increases
                    raw_rul = action.explanation.rul_hours or state.rul_hours
                    state.rul_hours = self._ewma_rul(mid, raw_rul)

                    # Store explanation text from Ollama/template
                    if (
                        action.explanation
                        and action.explanation.explanation_text
                    ):
                        self._last_explanation[mid] = (
                            action.explanation.explanation_text
                        )
                        state.last_explanation = (
                            action.explanation.explanation_text
                        )

                    # Build alert reason — prefer full explanation text
                    alert_reason = (
                        action.explanation.explanation_text
                        if action.explanation
                        and action.explanation.explanation_text
                        else action.alert_reason
                    )

                    alert_log.append({
                        "machine_id":  mid,
                        "risk_level":  action.risk_level,
                        "risk_score":  state.risk_score,
                        "reason":      alert_reason,
                        "timestamp":   action.timestamp,
                        "failure_mode": action.explanation.failure_mode
                        if action.explanation else "",
                        "rul_hours":   state.rul_hours,
                        "type":        "realtime",
                    })
                    if len(alert_log) > 200:
                        alert_log.pop(0)

                log.info(
                    "AlertAction — machine=%s level=%s score=%.1f explanation=%s",
                    mid,
                    action.risk_level,
                    state.risk_score,
                    "ollama" if len(alert_reason) > 80 else "template",
                )

            except queue.Empty:
                continue
            except Exception as exc:
                log.error("Action consume error: %s", exc)

    # ── Consume ThinkerAgent output ────────────
    def _consume_thinker(self):
        while not self._stop_event.is_set():
            try:
                decision: ThinkerDecision = self.thinker_queue.get(timeout=1.0)
                mid = decision.machine_id

                with state_lock:
                    state = machine_states[mid]

                    # ── 1. Risk score — EWMA smoothed ────────────────
                    state.risk_score = self._ewma_score(mid, decision.risk_score)

                    # ── 2. RUL — EWMA + never increases ──────────────
                    state.rul_hours = self._ewma_rul(mid, decision.rul_hours)

                    # ── 3. Failure mode — confirmed after 3× ─────────
                    state.failure_mode = self._stable_mode(
                        mid,
                        decision.failure_mode,
                        decision.confidence,
                    )

                    # ── 4. Risk level — confirmed after 3× ───────────
                    state.risk_level = self._stable_level(
                        mid,
                        decision.risk_level,
                        state.risk_score,
                    )

                    # ── 5. Anomaly score — EWMA smoothed ─────────────
                    if state.anomaly_score == 0.0:
                        state.anomaly_score = decision.anomaly_score
                    else:
                        state.anomaly_score = round(
                            (1 - ALPHA) * state.anomaly_score +
                            ALPHA * decision.anomaly_score,
                            3,
                        )

                    # ── 6. Timestamp ──────────────────────────────────
                    state.last_updated = decision.timestamp

                    # ── 7. Live sensor values — always raw ───────────
                    raw = decision.raw_reading
                    if raw:
                        state.temperature_C  = raw.temperature_C
                        state.vibration_mm_s = raw.vibration_mm_s
                        state.current_A      = raw.current_A
                        state.rpm            = raw.rpm
                        state.pressure_bar   = raw.pressure_bar

                    # ── 8. Carry last explanation into state ─────────
                    # So SSE always includes latest explanation text
                    if self._last_explanation.get(mid):
                        state.last_explanation = self._last_explanation[mid]

                    # ── 9. History buffer for sparkline (last 60) ────
                    state.history.append({
                        "timestamp":      decision.timestamp,
                        "risk_score":     state.risk_score,
                        "vibration_mm_s": state.vibration_mm_s,
                        "temperature_C":  state.temperature_C,
                        "anomaly_score":  state.anomaly_score,
                    })
                    if len(state.history) > 60:
                        state.history.pop(0)

            except queue.Empty:
                continue
            except Exception as exc:
                log.error("Thinker consume error: %s", exc)

    # ── SSE Broadcast Loop ─────────────────────
    def _broadcast_loop(self):
        """Push full state snapshot to all SSE clients every second."""
        while not self._stop_event.is_set():
            try:
                with state_lock:
                    payload = {
                        m: machine_states[m].to_dict()
                        for m in MACHINES
                    }

                if _predictor_agent is not None:
                    try:
                        payload["__predictions__"] = (
                            _predictor_agent.get_predictions()
                        )
                    except Exception:
                        pass

                _push_sse(payload)
                time.sleep(1.0)

            except Exception as exc:
                log.error("Broadcast error: %s", exc)


# ─────────────────────────────────────────────
# SSE Helpers
# ─────────────────────────────────────────────
def _push_sse(data: dict):
    """Push JSON data to all connected SSE clients."""
    msg  = f"data: {json.dumps(data)}\n\n"
    dead = []
    for client_q in sse_clients:
        try:
            client_q.put_nowait(msg)
        except queue.Full:
            dead.append(client_q)
    for d in dead:
        sse_clients.remove(d)


# ─────────────────────────────────────────────
# Flask Routes — Core
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", machines=MACHINES)

@app.route("/stream")
def stream():
    """SSE endpoint — browser connects here for live updates."""
    client_q: queue.Queue = queue.Queue(maxsize=30)
    sse_clients.append(client_q)

    def event_stream():
        try:
            while True:
                msg = client_q.get(timeout=30)
                yield msg
        except Exception:
            pass
        finally:
            if client_q in sse_clients:
                sse_clients.remove(client_q)

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

@app.route("/api/states")
def api_states():
    """Live state snapshot of all machines."""
    with state_lock:
        return jsonify({
            m: machine_states[m].to_dict() for m in MACHINES
        })

@app.route("/api/alerts")
def api_alerts():
    """Last 200 alerts."""
    with state_lock:
        return jsonify({
            "count":  len(alert_log),
            "alerts": list(reversed(alert_log)),
        })

@app.route("/api/status")
def api_status():
    """System health summary."""
    with state_lock:
        levels      = [machine_states[m].risk_level for m in MACHINES]
        emergencies = levels.count("emergency")
        criticals   = levels.count("critical")
        warnings    = levels.count("warning")
        return jsonify({
            "machines_online": len(MACHINES),
            "total_alerts":    len(alert_log),
            "emergencies":     emergencies,
            "criticals":       criticals,
            "warnings":        warnings,
            "timestamp":       datetime.utcnow().isoformat(),
        })


# ─────────────────────────────────────────────
# Flask Routes — Predictor
# ─────────────────────────────────────────────
@app.route("/api/predictions")
def api_predictions():
    if _predictor_agent is None:
        return jsonify({"error": "PredictorAgent not running"}), 503
    return jsonify(_predictor_agent.get_predictions())

@app.route("/api/predictions/<machine_id>")
def api_prediction_single(machine_id):
    if _predictor_agent is None:
        return jsonify({"error": "PredictorAgent not running"}), 503
    if machine_id not in MACHINES:
        return jsonify({"error": f"Unknown machine: {machine_id}"}), 404
    pred = _predictor_agent.get_prediction(machine_id)
    if pred is None:
        return jsonify({"error": f"No prediction yet for {machine_id}"}), 404
    return jsonify(pred)

@app.route("/api/trajectory/<machine_id>")
def api_trajectory(machine_id):
    if _predictor_agent is None:
        return jsonify({"error": "PredictorAgent not running"}), 503
    if machine_id not in MACHINES:
        return jsonify({"error": f"Unknown machine: {machine_id}"}), 404
    pred = _predictor_agent.get_prediction(machine_id)
    if pred is None:
        return jsonify({"error": f"No prediction yet for {machine_id}"}), 404
    return jsonify({
        "machine_id":              machine_id,
        "timestamp":               pred.get("timestamp"),
        "overall_risk_level":      pred.get("overall_risk_level"),
        "predicted_failure_hours": pred.get("predicted_failure_hours"),
        "trends":                  pred.get("trends", []),
    })

@app.route("/api/summary")
def api_summary():
    """
    Combined summary — machine states + predictions + alerts.
    Single endpoint for mobile app.
    """
    with state_lock:
        states        = {m: machine_states[m].to_dict() for m in MACHINES}
        recent_alerts = list(reversed(alert_log))[:20]

    predictions = {}
    if _predictor_agent is not None:
        try:
            predictions = _predictor_agent.get_predictions()
        except Exception:
            pass

    for mid in MACHINES:
        if mid in predictions:
            states[mid]["prediction"] = {
                "risk_level":       predictions[mid].get("overall_risk_level"),
                "failure_in_hours": predictions[mid].get("predicted_failure_hours"),
                "critical_sensor":  predictions[mid].get("most_critical_sensor"),
                "confidence":       predictions[mid].get("confidence"),
                "alert_message":    predictions[mid].get("alert_message"),
                "recommendation":   predictions[mid].get("recommendation"),
                "is_stable":        predictions[mid].get("is_stable"),
            }
        else:
            states[mid]["prediction"] = None

    with state_lock:
        levels = [machine_states[m].risk_level for m in MACHINES]

    return jsonify({
        "timestamp":       datetime.utcnow().isoformat(),
        "machines_online": len(MACHINES),
        "total_alerts":    len(alert_log),
        "emergencies":     levels.count("emergency"),
        "criticals":       levels.count("critical"),
        "warnings":        levels.count("warning"),
        "machines":        states,
        "recent_alerts":   recent_alerts,
    })

@app.route("/api/explanations")
def api_explanations():
    """Latest Ollama/template explanation per machine."""
    with state_lock:
        return jsonify({
            m: {
                "machine_id":       m,
                "risk_level":       machine_states[m].risk_level,
                "failure_mode":     machine_states[m].failure_mode,
                "explanation_text": getattr(
                    machine_states[m], "last_explanation", ""
                ),
                "last_updated":     machine_states[m].last_updated,
            }
            for m in MACHINES
        })

@app.route("/api/explanations/<machine_id>")
def api_explanation_single(machine_id):
    """Latest explanation for one machine."""
    if machine_id not in MACHINES:
        return jsonify({"error": f"Unknown machine: {machine_id}"}), 404
    with state_lock:
        state = machine_states[machine_id]
        return jsonify({
            "machine_id":       machine_id,
            "risk_level":       state.risk_level,
            "failure_mode":     state.failure_mode,
            "explanation_text": getattr(state, "last_explanation", ""),
            "last_updated":     state.last_updated,
        })


# ─────────────────────────────────────────────────────────────────────────────
# Flask Routes — Emergency Call
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/emergency-call", methods=["POST"])
def api_emergency_call():
    """
    Manual emergency call trigger from dashboard.
    Makes immediate Twilio call regardless of risk scores.
    """
    try:
        from twilio.rest import Client
        from shared.config import TWILIO_CONFIG
        from datetime import datetime
        
        # Get request data
        data = request.get_json() or {}
        reason = data.get("reason", "Manual emergency call from dashboard")
        timestamp = data.get("timestamp", datetime.utcnow().isoformat())
        
        # Get highest risk machine for context
        with state_lock:
            highest_risk_machine = max(
                MACHINES,
                key=lambda m: machine_states[m].risk_score
            )
            highest_state = machine_states[highest_risk_machine]
        
        # Build alert message
        message = (
            f"Emergency alert! Manual call triggered from dashboard. "
            f"Highest risk machine: {highest_risk_machine} with risk score {highest_state.risk_score:.1f}. "
            f"Failure mode: {highest_state.failure_mode}. "
            f"Remaining useful life: {highest_state.rul_hours:.1f} hours. "
            f"Please check the dashboard immediately at localhost:5000."
        )
        
        # Initialize Twilio client
        client = Client(
            TWILIO_CONFIG["account_sid"],
            TWILIO_CONFIG["auth_token"]
        )
        
        # Create TwiML for the call
        twiml = f'<Response><Say voice="alice">{message}</Say></Response>'
        
        # Make the call
        call = client.calls.create(
            twiml=twiml,
            to=TWILIO_CONFIG["admin_phone"],
            from_=TWILIO_CONFIG["twilio_phone"]
        )
        
        log.warning(
            "MANUAL EMERGENCY CALL — Triggered from dashboard | "
            "SID: %s | To: %s | Highest risk: %s (%.1f)",
            call.sid,
            TWILIO_CONFIG["admin_phone"],
            highest_risk_machine,
            highest_state.risk_score
        )
        
        return jsonify({
            "success": True,
            "call_sid": call.sid,
            "message": "Emergency call initiated successfully",
            "machine": highest_risk_machine,
            "risk_score": highest_state.risk_score,
            "timestamp": timestamp
        })
        
    except ImportError:
        log.error("Twilio SDK not installed")
        return jsonify({
            "success": False,
            "error": "Twilio SDK not installed. Run: pip install twilio"
        }), 500
        
    except Exception as e:
        log.error("Emergency call failed: %s", e, exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
def run_dashboard(
    action_queue:    queue.Queue,
    thinker_queue:   queue.Queue,
    predictor_agent: Optional[object] = None,
    host: str = "0.0.0.0",
    port: int  = 5000,
):
    global _predictor_agent
    _predictor_agent = predictor_agent

    agent = DashboardAgent(action_queue, thinker_queue)
    agent.start()
    log.info("Dashboard running at http://localhost:%d", port)
    app.run(host=host, port=port, debug=False, threaded=True)


# ─────────────────────────────────────────────
# Standalone Test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import random

    action_q  = queue.Queue()
    thinker_q = queue.Queue()

    def inject_fake_data():
        from shared.contracts import (
            Explanation, AlertAction,
            ThinkerDecision, SensorReading,
        )
        levels = ["healthy", "watch", "warning", "critical", "emergency"]
        modes  = ["healthy", "bearing_wear", "thermal_runaway", "overload"]

        while True:
            for mid in MACHINES:
                ts  = datetime.utcnow().isoformat()
                lvl = random.choice(levels)
                raw = SensorReading(
                    machine_id     = mid,
                    timestamp      = ts,
                    temperature_C  = round(random.uniform(60, 120), 1),
                    vibration_mm_s = round(random.uniform(0.5, 8.0), 2),
                    rpm            = round(random.uniform(800, 3200), 0),
                    current_A      = round(random.uniform(8, 25), 1),
                    pressure_bar   = round(random.uniform(1.0, 6.0), 2),
                    status         = "running",
                )
                decision = ThinkerDecision(
                    machine_id     = mid,
                    timestamp      = ts,
                    risk_score     = round(random.uniform(10, 95), 1),
                    risk_level     = lvl,
                    failure_mode   = random.choice(modes),
                    rul_hours      = round(random.uniform(1, 50), 1),
                    confidence     = round(random.uniform(0.6, 1.0), 2),
                    trend_severity = round(random.uniform(0, 1), 2),
                    anomaly_score  = round(random.uniform(0, 1), 2),
                    raw_reading    = raw,
                )
                thinker_q.put(decision)

                if lvl in ("warning", "critical", "emergency"):
                    exp = Explanation(
                        machine_id       = mid,
                        timestamp        = ts,
                        severity         = lvl,
                        risk_score       = decision.risk_score,
                        failure_mode     = decision.failure_mode,
                        rul_hours        = decision.rul_hours,
                        explanation_text = (
                            f"{mid} detected {decision.failure_mode}. "
                            f"Risk score {decision.risk_score:.1f}. "
                            f"RUL {decision.rul_hours:.1f}h remaining. "
                            f"Recommend immediate inspection of affected subsystem."
                        ),
                        raw_decision = None,
                    )
                    action = AlertAction(
                        machine_id         = mid,
                        timestamp          = ts,
                        risk_score         = decision.risk_score,
                        risk_level         = lvl,
                        should_alert       = True,
                        should_schedule    = lvl in ("critical", "emergency"),
                        should_shutdown    = lvl == "emergency",
                        alert_reason       = (
                            f"Machine {mid} | risk={lvl.upper()} | "
                            f"score={decision.risk_score:.1f} | "
                            f"failure={decision.failure_mode}"
                        ),
                        explanation        = exp,
                        posted_alert       = True,
                        posted_maintenance = lvl in ("critical", "emergency"),
                    )
                    action_q.put(action)

            time.sleep(2)

    injector = threading.Thread(target=inject_fake_data, daemon=True)
    injector.start()
    run_dashboard(action_q, thinker_q)