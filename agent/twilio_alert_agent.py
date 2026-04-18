# agent/twilio_alert_agent.py
"""
Twilio Alert Agent
Responsibility:
  - Monitor risk scores from ThinkerAgent
  - Track when risk > 50 for 10 consecutive seconds
  - Make phone call to admin via Twilio when threshold is crossed
  - Debounce to prevent repeated calls (5 min cooldown per machine)
"""
import sys
import os
import queue
import threading
import logging
import time
from datetime import datetime, timezone
from typing import Dict, Optional
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.contracts import ThinkerDecision
from shared.config import MACHINES, TWILIO_CONFIG

# ── Twilio imports ────────────────────────────────────────────────────────────
try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    logging.warning("Twilio not installed. Run: pip install twilio")

# ── Logger ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [TwilioAlert] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("TwilioAlert")

# ── Twilio Configuration ──────────────────────────────────────────────────────
TWILIO_ACCOUNT_SID = TWILIO_CONFIG["account_sid"]
TWILIO_AUTH_TOKEN  = TWILIO_CONFIG["auth_token"]
TWILIO_PHONE       = TWILIO_CONFIG["twilio_phone"]
ADMIN_PHONE        = TWILIO_CONFIG["admin_phone"]

# ── Alert Configuration ───────────────────────────────────────────────────────
RISK_THRESHOLD     = TWILIO_CONFIG["risk_threshold"]
DURATION_SECONDS   = TWILIO_CONFIG["duration_seconds"]
DEBOUNCE_SECONDS   = TWILIO_CONFIG["debounce_seconds"]

# ── TwiML Message ─────────────────────────────────────────────────────────────
ALERT_MESSAGE_TEMPLATE = (
    "Alert! Machine {machine_id} has exceeded risk threshold. "
    "Current risk score is {risk_score:.1f}. "
    "Failure mode: {failure_mode}. "
    "Remaining useful life: {rul_hours:.1f} hours. "
    "Please check the dashboard immediately."
)


# ═════════════════════════════════════════════════════════════════════════════
# PER-MACHINE TRACKING STATE
# ═════════════════════════════════════════════════════════════════════════════
class _MachineAlertState:
    """Tracks alert state for one machine."""

    def __init__(self, machine_id: str):
        self.machine_id = machine_id
        
        # Track risk scores with timestamps
        self.risk_history: deque = deque(maxlen=20)  # (timestamp, risk_score)
        
        # Last alert time for debouncing
        self.last_alert_time: Optional[float] = None
        
        # Flag to track if currently in high-risk state
        self.in_high_risk_state = False

    def add_reading(self, risk_score: float, timestamp: float) -> None:
        """Add a new risk score reading."""
        self.risk_history.append((timestamp, risk_score))

    def is_debounced(self, now: float) -> bool:
        """Check if we're still in debounce cooldown."""
        if self.last_alert_time is None:
            return False
        return (now - self.last_alert_time) < DEBOUNCE_SECONDS

    def check_threshold_exceeded(self, now: float) -> bool:
        """
        Check if risk has been > RISK_THRESHOLD for DURATION_SECONDS.
        Returns True if alert should be triggered.
        """
        if len(self.risk_history) == 0:
            return False

        # Get readings from the last DURATION_SECONDS
        cutoff_time = now - DURATION_SECONDS
        recent_readings = [
            (ts, score) for ts, score in self.risk_history
            if ts >= cutoff_time
        ]

        if len(recent_readings) == 0:
            return False

        # Check if ALL recent readings exceed threshold
        all_above_threshold = all(
            score > RISK_THRESHOLD for _, score in recent_readings
        )

        # Check if we have readings spanning the full duration
        time_span = now - recent_readings[0][0]
        has_sufficient_duration = time_span >= DURATION_SECONDS

        return all_above_threshold and has_sufficient_duration

    def record_alert(self, now: float) -> None:
        """Record that an alert was sent."""
        self.last_alert_time = now
        self.in_high_risk_state = True

    def reset_high_risk_state(self) -> None:
        """Reset high risk state when risk drops below threshold."""
        self.in_high_risk_state = False


# ═════════════════════════════════════════════════════════════════════════════
# TWILIO ALERT AGENT
# ═════════════════════════════════════════════════════════════════════════════
class TwilioAlertAgent:
    """
    Monitors ThinkerDecision stream and triggers Twilio calls
    when risk > 50 for 10 consecutive seconds.
    """

    def __init__(
        self,
        thinker_queue: queue.Queue,
        admin_phone: str = ADMIN_PHONE,
    ):
        """
        Parameters
        ----------
        thinker_queue : queue.Queue
            Queue receiving ThinkerDecision objects
        admin_phone : str
            Phone number to call (E.164 format: +1234567890)
        """
        self.thinker_queue = thinker_queue
        self.admin_phone = admin_phone

        # Per-machine state tracking
        self._states: Dict[str, _MachineAlertState] = {
            m: _MachineAlertState(m) for m in MACHINES
        }

        # Twilio client
        self._twilio_client: Optional[Client] = None
        if TWILIO_AVAILABLE:
            try:
                self._twilio_client = Client(
                    TWILIO_ACCOUNT_SID,
                    TWILIO_AUTH_TOKEN
                )
                log.info("Twilio client initialized successfully.")
            except Exception as e:
                log.error("Failed to initialize Twilio client: %s", e)
                self._twilio_client = None
        else:
            log.warning("Twilio not available - alerts will be logged only.")

        # Thread control
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        log.info(
            "TwilioAlertAgent initialized — threshold=%.1f duration=%ds debounce=%ds",
            RISK_THRESHOLD, DURATION_SECONDS, DEBOUNCE_SECONDS
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def start(self) -> None:
        """Start the monitoring thread."""
        self._thread = threading.Thread(
            target=self._run,
            name="TwilioAlert",
            daemon=True,
        )
        self._thread.start()
        log.info("TwilioAlertAgent started.")

    def stop(self) -> None:
        """Stop the monitoring thread."""
        self._stop_event.set()
        log.info("TwilioAlertAgent stopped.")

    def is_alive(self) -> bool:
        """Check if monitoring thread is running."""
        return self._thread is not None and self._thread.is_alive()

    # ── Main monitoring loop ──────────────────────────────────────────────────
    def _run(self) -> None:
        """Main loop - consume ThinkerDecision and check thresholds."""
        while not self._stop_event.is_set():
            try:
                decision: ThinkerDecision = self.thinker_queue.get(timeout=2.0)
                self._process_decision(decision)
            except queue.Empty:
                continue
            except Exception as e:
                log.error("Monitoring loop error: %s", e, exc_info=True)

        log.info("TwilioAlertAgent monitoring loop stopped.")

    def _process_decision(self, decision: ThinkerDecision) -> None:
        """Process a single ThinkerDecision and check if alert needed."""
        mid = decision.machine_id
        state = self._states.get(mid)

        if state is None:
            log.warning("Unknown machine_id: %s", mid)
            return

        now = time.time()
        risk_score = decision.risk_score

        # Add reading to history
        state.add_reading(risk_score, now)

        # If risk dropped below threshold, reset high-risk state
        if risk_score <= RISK_THRESHOLD and state.in_high_risk_state:
            state.reset_high_risk_state()
            log.info(
                "[%s] Risk dropped below threshold (%.1f) — reset alert state",
                mid, risk_score
            )

        # Check if we should trigger an alert
        if risk_score > RISK_THRESHOLD:
            # Check debounce
            if state.is_debounced(now):
                return

            # Check if threshold exceeded for required duration
            if state.check_threshold_exceeded(now):
                # Only alert if not already in high-risk state
                if not state.in_high_risk_state:
                    self._trigger_alert(decision, state, now)

    def _trigger_alert(
        self,
        decision: ThinkerDecision,
        state: _MachineAlertState,
        now: float,
    ) -> None:
        """Trigger Twilio call to admin."""
        mid = decision.machine_id

        # Build alert message
        message = ALERT_MESSAGE_TEMPLATE.format(
            machine_id=mid,
            risk_score=decision.risk_score,
            failure_mode=decision.failure_mode,
            rul_hours=decision.rul_hours,
        )

        log.warning(
            "═══════════════════════════════════════════════════════════"
        )
        log.warning(
            "ALERT TRIGGERED — [%s] risk=%.1f (threshold=%.1f for %ds)",
            mid, decision.risk_score, RISK_THRESHOLD, DURATION_SECONDS
        )
        log.warning("Message: %s", message)
        log.warning(
            "═══════════════════════════════════════════════════════════"
        )

        # Make Twilio call
        success = self._make_call(message, mid)

        if success:
            # Record alert to prevent repeated calls
            state.record_alert(now)
            log.info(
                "[%s] Alert call sent successfully — debounce active for %ds",
                mid, DEBOUNCE_SECONDS
            )
        else:
            log.error("[%s] Failed to send alert call", mid)

    def _make_call(self, message: str, machine_id: str) -> bool:
        """
        Make a Twilio call to admin with the alert message.
        
        Returns
        -------
        bool
            True if call was initiated successfully
        """
        if self._twilio_client is None:
            log.warning(
                "[%s] Twilio client not available — alert logged only",
                machine_id
            )
            return False

        try:
            # Create TwiML for the call
            # Twilio will read this message using text-to-speech
            twiml = f'<Response><Say voice="alice">{message}</Say></Response>'

            # Make the call
            call = self._twilio_client.calls.create(
                twiml=twiml,
                to=self.admin_phone,
                from_=TWILIO_PHONE
            )

            log.info(
                "[%s] Twilio call initiated — SID: %s to: %s",
                machine_id, call.sid, self.admin_phone
            )
            return True

        except Exception as e:
            log.error(
                "[%s] Twilio call failed: %s",
                machine_id, e, exc_info=True
            )
            return False


# ═════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import signal
    from shared.contracts import SensorReading

    log.info("=== TwilioAlertAgent Standalone Test ===")
    log.info("This will simulate high risk readings and trigger alerts")
    log.info("Press Ctrl+C to stop")
    log.info("")

    # Create test queue
    test_queue = queue.Queue()

    # Create agent (use test phone number)
    agent = TwilioAlertAgent(
        thinker_queue=test_queue,
        admin_phone="+1234567890"  # Replace with your test number
    )
    agent.start()

    stop_flag = threading.Event()

    def _sigint(sig, frame):
        print("\n[test] Ctrl-C — stopping ...")
        stop_flag.set()
        agent.stop()

    signal.signal(signal.SIGINT, _sigint)

    # Simulate readings
    log.info("Simulating normal readings (risk < 50)...")
    for i in range(5):
        decision = ThinkerDecision(
            machine_id="CNC_01",
            timestamp=datetime.now(timezone.utc).isoformat(),
            risk_score=30.0,
            risk_level="watch",
            failure_mode="healthy",
            rul_hours=100.0,
            confidence=0.8,
            trend_severity=0.2,
            anomaly_score=0.3,
        )
        test_queue.put(decision)
        time.sleep(1)

    log.info("Simulating HIGH RISK readings (risk > 50 for 10s)...")
    for i in range(12):
        decision = ThinkerDecision(
            machine_id="CNC_01",
            timestamp=datetime.now(timezone.utc).isoformat(),
            risk_score=75.0,
            risk_level="critical",
            failure_mode="bearing_wear",
            rul_hours=5.0,
            confidence=0.9,
            trend_severity=0.8,
            anomaly_score=0.85,
        )
        test_queue.put(decision)
        time.sleep(1)

    log.info("Alert should have been triggered!")
    log.info("Waiting 5 seconds...")
    time.sleep(5)

    agent.stop()
    log.info("=== Test Complete ===")
