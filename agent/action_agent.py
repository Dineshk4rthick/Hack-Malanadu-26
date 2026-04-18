# agent/action_agent.py
import queue
import threading
import time
import logging
import requests
from datetime import datetime
from typing import Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.contracts import (
    Explanation,
    AlertAction,
    AlertPayload,
    MaintenancePayload,
)
from shared.config import (
    SERVER_BASE_URL,
    ESCALATION,
    SHUTDOWN_RUL_THRESHOLD,
)

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ActionAgent] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ActionAgent")

# ─────────────────────────────────────────────
# Priority Mapping
# ─────────────────────────────────────────────
PRIORITY_MAP = {
    "emergency": 1,
    "critical":  2,
    "warning":   3,
    "watch":     4,
    "healthy":   5,
}

# ─────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────
ALERT_URL       = f"{SERVER_BASE_URL}/alert"
MAINTENANCE_URL = f"{SERVER_BASE_URL}/schedule-maintenance"


# ─────────────────────────────────────────────
# ActionAgent Class
# ─────────────────────────────────────────────
class ActionAgent:
    """
    Consumes Explanation objects from explainer_queue.
    Evaluates risk level and RUL → builds AlertAction.
    POSTs to /alert and /schedule-maintenance as needed.
    Emergency shutdown has no server endpoint — logged locally.
    Pushes AlertAction to action_queue for DashboardAgent.
    Uses a priority queue so emergency items are processed first.
    """

    def __init__(
        self,
        explainer_queue: queue.Queue,
        action_queue:    queue.Queue,
    ):
        self.explainer_queue = explainer_queue
        self.action_queue    = action_queue

        # Internal priority queue: (priority_int, timestamp_str, Explanation)
        self._priority_queue: queue.PriorityQueue = queue.PriorityQueue()
        self._stop_event     = threading.Event()

        self._ingest_thread = threading.Thread(
            target=self._ingest_loop,
            name="ActionAgent-Ingest",
            daemon=True,
        )
        self._process_thread = threading.Thread(
            target=self._process_loop,
            name="ActionAgent-Process",
            daemon=True,
        )

        # HTTP session for connection reuse
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})
        log.info("ActionAgent initialised.")

    # ─────────────────────────────────────────
    # Public Control
    # ─────────────────────────────────────────
    def start(self):
        self._ingest_thread.start()
        self._process_thread.start()
        log.info("ActionAgent started (ingest + process threads running).")

    def stop(self):
        self._stop_event.set()
        log.info("ActionAgent stop requested.")

    # ─────────────────────────────────────────
    # Ingest Loop — explainer_queue → priority queue
    # ─────────────────────────────────────────
    def _ingest_loop(self):
        while not self._stop_event.is_set():
            try:
                explanation: Explanation = self.explainer_queue.get(timeout=1.0)
                priority = self._get_priority(explanation)
                self._priority_queue.put(
                    (priority, explanation.timestamp, explanation)
                )
                log.debug(
                    "Ingested [%s] machine=%s priority=%d",
                    explanation.severity,
                    explanation.machine_id,
                    priority,
                )
            except queue.Empty:
                continue
            except Exception as exc:
                log.error("Ingest error: %s", exc)

    # ─────────────────────────────────────────
    # Process Loop — priority queue → API calls
    # ─────────────────────────────────────────
    def _process_loop(self):
        while not self._stop_event.is_set():
            try:
                _, _, explanation = self._priority_queue.get(timeout=1.0)
                alert_action = self._build_alert_action(explanation)
                self._execute_actions(alert_action)
                self.action_queue.put(alert_action)
                log.info(
                    "Processed [%s] machine=%-14s risk=%.1f | "
                    "alert=%s maintenance=%s shutdown=%s",
                    alert_action.risk_level.upper(),
                    alert_action.machine_id,
                    alert_action.risk_score,
                    "OK" if alert_action.posted_alert       else "NO",
                    "OK" if alert_action.posted_maintenance  else "NO",
                    "OK" if alert_action.should_shutdown     else "NO",
                )
            except queue.Empty:
                continue
            except Exception as exc:
                log.error("Process error: %s", exc)

    # ─────────────────────────────────────────
    # Build AlertAction
    # ─────────────────────────────────────────
    def _build_alert_action(self, explanation: Explanation) -> AlertAction:
        risk_level = (explanation.severity or "watch").lower()
        flags      = ESCALATION.get(risk_level, ESCALATION["watch"])

        rul = explanation.rul_hours
        should_shutdown = (
            flags["shutdown"] and
            rul is not None and
            rul <= SHUTDOWN_RUL_THRESHOLD
        )

        alert_reason = self._build_reason(explanation, rul, should_shutdown)

        return AlertAction(
            machine_id         = explanation.machine_id,
            timestamp          = explanation.timestamp,
            risk_score         = explanation.risk_score or 0.0,
            risk_level         = risk_level,
            should_alert       = flags["alert"],
            should_schedule    = flags["maintenance"],
            should_shutdown    = should_shutdown,
            alert_reason       = alert_reason,
            explanation        = explanation,
            posted_alert       = False,
            posted_maintenance = False,
        )

    # ─────────────────────────────────────────
    # Execute Actions — POST to APIs
    # ─────────────────────────────────────────
    def _execute_actions(self, alert_action: AlertAction):
        priority = PRIORITY_MAP.get(alert_action.risk_level, 4)
        exp      = alert_action.explanation

        # 1. POST /alert
        if alert_action.should_alert:
            payload = AlertPayload(
                machine_id   = alert_action.machine_id,
                reason       = exp.explanation_text,
                risk_level   = alert_action.risk_level,
                risk_score   = alert_action.risk_score,
                failure_mode = exp.failure_mode,
                rul_hours    = exp.rul_hours or 0.0,
                priority     = priority,
            )
            success = self._post(ALERT_URL, payload.to_dict(), "ALERT")
            alert_action.posted_alert = success

        # 2. POST /schedule-maintenance
        if alert_action.should_schedule:
            payload = MaintenancePayload(
                machine_id         = alert_action.machine_id,
                scheduled_at       = alert_action.timestamp,
                failure_mode       = exp.failure_mode,
                rul_hours          = exp.rul_hours or 0.0,
                recommended_action = alert_action.alert_reason,
                priority           = priority,
            )
            success = self._post(MAINTENANCE_URL, payload.to_dict(), "MAINTENANCE")
            alert_action.posted_maintenance = success

        # 3. SHUTDOWN — no server endpoint, log locally + raise emergency alert
        if alert_action.should_shutdown:
            log.critical(
                "EMERGENCY SHUTDOWN TRIGGERED — machine=%s RUL=%.1fh failure=%s",
                alert_action.machine_id,
                exp.rul_hours or 0.0,
                exp.failure_mode,
            )
            shutdown_payload = {
                "machine_id":   alert_action.machine_id,
                "reason":       f"EMERGENCY SHUTDOWN — {alert_action.alert_reason}",
                "risk_level":   "emergency",
                "risk_score":   alert_action.risk_score,
                "failure_mode": exp.failure_mode,
                "rul_hours":    exp.rul_hours or 0.0,
                "priority":     1,
            }
            self._post(ALERT_URL, shutdown_payload, "SHUTDOWN-ALERT")

    # ─────────────────────────────────────────
    # HTTP POST Helper
    # ─────────────────────────────────────────
    def _post(self, url: str, payload: dict, label: str) -> bool:
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                response = self._session.post(url, json=payload, timeout=5)
                if response.status_code in (200, 201, 202):
                    log.info(
                        "POST %-15s -> %s [%d] OK",
                        label, url, response.status_code
                    )
                    return True
                else:
                    log.warning(
                        "POST %-15s -> %s [%d] attempt %d/%d",
                        label, url, response.status_code, attempt, max_retries
                    )
            except requests.exceptions.ConnectionError:
                log.warning(
                    "POST %-15s -> %s connection refused, attempt %d/%d",
                    label, url, attempt, max_retries
                )
            except requests.exceptions.Timeout:
                log.warning(
                    "POST %-15s -> %s timed out, attempt %d/%d",
                    label, url, attempt, max_retries
                )
            except Exception as exc:
                log.error("POST %-15s unexpected error: %s", label, exc)
                return False

            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

        log.error(
            "POST %-15s -> %s FAILED after %d attempts.",
            label, url, max_retries
        )
        return False

    # ─────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────
    @staticmethod
    def _get_priority(explanation: Explanation) -> int:
        return PRIORITY_MAP.get(
            (explanation.severity or "watch").lower(), 4
        )

    @staticmethod
    def _build_reason(
        explanation:    Explanation,
        rul:            Optional[float],
        should_shutdown: bool,
    ) -> str:
        parts = [
            f"Machine {explanation.machine_id}",
            f"risk={explanation.severity.upper()}",
            f"score={explanation.risk_score:.1f}",
            f"failure={explanation.failure_mode}",
        ]
        if rul is not None:
            parts.append(f"RUL={rul:.1f}h")
        if should_shutdown:
            parts.append("EMERGENCY SHUTDOWN TRIGGERED")
        return " | ".join(parts)


# ─────────────────────────────────────────────
# Standalone Test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import queue as Q

    log.info("=== ActionAgent Standalone Test ===")

    explainer_q = Q.Queue()
    action_q    = Q.Queue()

    fake_explanation = Explanation(
        machine_id       = "CNC_01",
        timestamp        = datetime.utcnow().isoformat(),
        severity         = "emergency",
        risk_score       = 91.5,
        failure_mode     = "bearing_wear",
        rul_hours        = 1.5,
        explanation_text = (
            "CNC_01 is showing critical vibration and temperature spikes. "
            "Bearing wear detected. RUL estimated at 1.5 hours. "
            "Immediate shutdown and inspection recommended."
        ),
        raw_decision = None,
    )

    explainer_q.put(fake_explanation)

    agent = ActionAgent(explainer_q, action_q)
    agent.start()

    time.sleep(15)

    if not action_q.empty():
        result: AlertAction = action_q.get()
        log.info("─── AlertAction Result ───")
        log.info("  machine_id         : %s", result.machine_id)
        log.info("  risk_level         : %s", result.risk_level)
        log.info("  risk_score         : %.1f", result.risk_score)
        log.info("  should_alert       : %s", result.should_alert)
        log.info("  should_schedule    : %s", result.should_schedule)
        log.info("  should_shutdown    : %s", result.should_shutdown)
        log.info("  posted_alert       : %s", result.posted_alert)
        log.info("  posted_maintenance : %s", result.posted_maintenance)
        log.info("  alert_reason       : %s", result.alert_reason)
    else:
        log.warning("action_queue is empty — check logs above.")

    agent.stop()
    log.info("=== Test Complete ===")