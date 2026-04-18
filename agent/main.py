# agent/main.py
import queue
import threading
import time
import logging
import signal
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.sensor_agent     import SensorAgent
from agent.thinker_agent    import ThinkerAgent
from agent.explainer_agent  import ExplainerAgent
from agent.action_agent     import ActionAgent
from agent.predictor_agent  import PredictorAgent
from agent.twilio_alert_agent import TwilioAlertAgent
from dashboard.dashboard_agent import run_dashboard

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [Main] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Main")

# ─────────────────────────────────────────────
# Global agent references (for shutdown)
# ─────────────────────────────────────────────
_sensor_agent    = None
_thinker_agent   = None
_explainer_agent = None
_action_agent    = None
_predictor_agent = None
_twilio_agent    = None

# ─────────────────────────────────────────────
# Graceful Shutdown Handler
# ─────────────────────────────────────────────
def _shutdown(signum, frame):
    log.info("")
    log.info("════════════════════════════════════")
    log.info("  Shutdown signal — stopping pipeline...")
    log.info("════════════════════════════════════")

    if _twilio_agent:
        _twilio_agent.stop()
        log.info("  TwilioAlertAgent stopped")

    if _predictor_agent:
        _predictor_agent.stop()
        log.info("  PredictorAgent stopped")

    if _action_agent:
        _action_agent.stop()
        log.info("  ActionAgent stopped")

    if _explainer_agent:
        _explainer_agent.stop()
        log.info("  ExplainerAgent stopped")

    if _thinker_agent:
        _thinker_agent.stop()
        log.info("  ThinkerAgent stopped")

    if _sensor_agent:
        _sensor_agent.stop()
        log.info("  SensorAgent stopped")

    log.info("  All agents stopped. Goodbye.")
    log.info("════════════════════════════════════")
    sys.exit(0)


# ─────────────────────────────────────────────
# Health Monitor
# ─────────────────────────────────────────────
def _health_monitor(
    thinker_q:   queue.Queue,
    explainer_q: queue.Queue,
    action_q:    queue.Queue,
):
    """Logs queue depths every 30 seconds so you can spot backlogs."""
    while True:
        try:
            time.sleep(30)
            log.info(
                "── Queue Health ──"
                " thinker=%d  explainer=%d  action=%d",
                thinker_q.qsize(),
                explainer_q.qsize(),
                action_q.qsize(),
            )
        except Exception as exc:
            log.error("Health monitor error: %s", exc)


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────
def main():
    global _sensor_agent, _thinker_agent, _explainer_agent, _action_agent, _predictor_agent, _twilio_agent

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    log.info("════════════════════════════════════════════════")
    log.info("  PREDICTIVE MAINTENANCE — MULTI-AGENT SYSTEM  ")
    log.info("════════════════════════════════════════════════")

    # ── Step 1: SensorAgent ───────────────────────────────────────────────────
    log.info("Step 1 — Creating SensorAgent...")
    _sensor_agent = SensorAgent()
    log.info("  SensorAgent ready")

    # ── Step 2: ThinkerAgent ──────────────────────────────────────────────────
    log.info("Step 2 — Creating ThinkerAgent...")
    _thinker_agent = ThinkerAgent(
        sensor_queue=_sensor_agent.queue,
    )
    log.info("  ThinkerAgent ready")

    # ── Step 3: Create inter-agent queues ─────────────────────────────────────
    log.info("Step 3 — Creating inter-agent queues...")
    explainer_queue = queue.Queue(maxsize=200)
    action_queue    = queue.Queue(maxsize=200)
    log.info("  Queues ready")

    # ── Step 4: ExplainerAgent ────────────────────────────────────────────────
    log.info("Step 4 — Creating ExplainerAgent...")
    _explainer_agent = ExplainerAgent(
        thinker_queue=_thinker_agent.queue,
        explainer_queue=explainer_queue,
    )
    log.info("  ExplainerAgent ready")

    # ── Step 5: ActionAgent ───────────────────────────────────────────────────
    log.info("Step 5 — Creating ActionAgent...")
    _action_agent = ActionAgent(
        explainer_queue=explainer_queue,
        action_queue=action_queue,
    )
    log.info("  ActionAgent ready")

    # ── Step 5b: PredictorAgent ───────────────────────────────────────────────
    log.info("Step 5b — Creating PredictorAgent...")
    _predictor_agent = PredictorAgent(
        output_queue=explainer_queue,
        analysis_interval=300,
    )
    log.info("  PredictorAgent ready")

    # ── Step 5c: TwilioAlertAgent ─────────────────────────────────────────────
    log.info("Step 5c — Creating TwilioAlertAgent...")
    from shared.config import TWILIO_CONFIG
    _twilio_agent = TwilioAlertAgent(
        thinker_queue=_thinker_agent.queue,
        admin_phone=TWILIO_CONFIG["admin_phone"],
    )
    log.info("  TwilioAlertAgent ready (monitors risk > 50 for 10s)")

    # ── Step 6: Start agents in pipeline order ────────────────────────────────
    log.info("Step 6 — Starting agent pipeline...")

    _sensor_agent.start()
    log.info("  SensorAgent started")

    _thinker_agent.start()
    log.info("  ThinkerAgent started")

    _explainer_agent.start()
    log.info("  ExplainerAgent started")

    _action_agent.start()
    log.info("  ActionAgent started")

    _predictor_agent.start()
    log.info("  PredictorAgent started")

    _twilio_agent.start()
    log.info("  TwilioAlertAgent started")

    # ── Step 7: Health monitor ────────────────────────────────────────────────
    log.info("Step 7 — Starting health monitor...")
    health_thread = threading.Thread(
        target=_health_monitor,
        args=(
            _thinker_agent.queue,
            explainer_queue,
            action_queue,
        ),
        name="HealthMonitor",
        daemon=True,
    )
    health_thread.start()
    log.info("  Health monitor started (reports every 30s)")

    # ── Step 8: Flask dashboard ───────────────────────────────────────────────
    log.info("Step 8 — Starting Flask dashboard at localhost:5000...")
    dashboard_thread = threading.Thread(
        target=run_dashboard,
        args=(
            action_queue,
            _thinker_agent.queue,
        ),
        kwargs={
            "predictor_agent": _predictor_agent,
            "host": "0.0.0.0",
            "port": 5000,
        },
        name="DashboardFlask",
        daemon=True,
    )
    dashboard_thread.start()
    log.info("  Dashboard started — http://localhost:5000")

    # ── Step 9: Summary ───────────────────────────────────────────────────────
    time.sleep(2)
    log.info("")
    log.info("════════════════════════════════════════════════")
    log.info("  PIPELINE RUNNING — ALL SYSTEMS GO            ")
    log.info("════════════════════════════════════════════════")
    log.info("  Hackathon server  : http://localhost:3000     ")
    log.info("  Flask dashboard   : http://localhost:5000     ")
    log.info("  Ollama LLM        : http://localhost:11434    ")
    log.info("  Machines          : CNC_01 | CNC_02 | PUMP_03 | CONVEYOR_04")
    log.info("  Predictions API   : http://localhost:5000/api/predictions  ")
    log.info("  Summary API       : http://localhost:5000/api/summary      ")
    log.info("  Twilio Alerts     : ACTIVE (risk > 50 for 10s triggers call)")
    log.info("  Press Ctrl+C to stop                         ")
    log.info("════════════════════════════════════════════════")
    log.info("")

    # ── Step 10: Keep main thread alive ───────────────────────────────────────
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()