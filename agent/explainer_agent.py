# agent/explainer_agent.py
"""
Consumes ThinkerDecision from thinker_queue.
Uses Ollama (llama3.1:8b — local) to generate plain-English explanation.
Produces Explanation → pushed to explainer_queue.
No API key needed. Runs 100% offline via Ollama at localhost:11434.
"""
import os
import time
import threading
import queue
import logging
from datetime import datetime
import ollama

# ── path fix ──────────────────────────────────────────────────────────────────
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from shared.contracts import ThinkerDecision, Explanation
from shared.config import (
    SHUTDOWN_RUL_THRESHOLD,
    ESCALATION,
)

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s [EXPLAINER] %(levelname)s — %(message)s",
)
log = logging.getLogger("explainer_agent")

# ── Ollama constants ──────────────────────────────────────────────────────────
OLLAMA_MODEL     = "llama3.1:8b"
OLLAMA_HOST      = "http://localhost:11434"

# ── retry constants ───────────────────────────────────────────────────────────
MAX_RETRIES      = 3
RETRY_DELAY_SEC  = 3

# ── debounce cooldown per risk level (seconds) ────────────────────────────────
OLLAMA_COOLDOWN = {
    "emergency": 10,
    "critical":  30,
    "warning":   60,
}


# ─────────────────────────────────────────────────────────────────────────────
#  Prompt builder
# ─────────────────────────────────────────────────────────────────────────────
def _build_prompt(decision: ThinkerDecision) -> str:
    raw = decision.raw_reading

    field_labels = {
        "temperature_C"  : ("Temperature", "°C"),
        "vibration_mm_s" : ("Vibration",   "mm/s"),
        "current_A"      : ("Current",     "A"),
        "rpm"            : ("RPM",         "rpm"),
        "pressure_bar"   : ("Pressure",    "bar"),
    }

    sensor_lines = []
    if raw is not None:
        for attr, (label, unit) in field_labels.items():
            val = getattr(raw, attr, None)
            if val is not None:
                sensor_lines.append(f"  • {label}: {val:.2f} {unit}")

    sensor_block = (
        "\n".join(sensor_lines) if sensor_lines
        else "  • (no raw sensor data)"
    )

    failure_mode   = decision.failure_mode
    rul_hours      = decision.rul_hours
    trend_severity = decision.trend_severity
    risk_score     = decision.risk_score
    severity       = decision.risk_level
    anomaly_score  = decision.anomaly_score

    rul_str   = f"{rul_hours:.1f} hours"   if rul_hours      is not None else "unknown"
    trend_str = f"{trend_severity:.2f}"    if trend_severity is not None else "unknown"
    anom_str  = f"{anomaly_score:.3f}"     if anomaly_score  is not None else "unknown"
    risk_str  = f"{risk_score:.1f} / 100" if risk_score     is not None else "unknown"

    flags    = ESCALATION.get(severity, {})
    flag_str = ", ".join(k for k, v in flags.items() if v) or "none"

    shutdown_hint = ""
    if rul_hours is not None and rul_hours <= SHUTDOWN_RUL_THRESHOLD:
        shutdown_hint = (
            f"\n⚠️  RUL is critically low ({rul_hours:.1f} h). "
            "Immediate shutdown may be required."
        )

    prompt = f"""You are an industrial-maintenance AI assistant.
A predictive-maintenance system has flagged an anomaly on a factory machine.
Your job is to write a concise, plain-English explanation (4-6 sentences)
for a maintenance engineer on the factory floor.

## Machine & Severity
- Machine ID  : {decision.machine_id}
- Severity    : {severity.upper()}
- Timestamp   : {decision.timestamp}

## Live Sensor Readings
{sensor_block}

## Model Outputs
- Isolation-Forest anomaly score : {anom_str}   (0=normal, 1=highly abnormal)
- Predicted failure mode         : {failure_mode}
- Remaining Useful Life (RUL)    : {rul_str}
- Trend severity (0-1 scale)     : {trend_str}
- Overall risk score             : {risk_str}
{shutdown_hint}

## Actions Triggered
{flag_str}

## Your Instructions
1. Explain WHAT is wrong with the machine in simple terms.
2. Explain WHY the system flagged it — refer to specific sensor values or scores.
3. State the RISK if the issue is ignored.
4. Give ONE clear recommended action for the engineer.
5. Write in flowing paragraphs — no bullet points.
6. Maximum 6 sentences. Do NOT invent data not shown above.

Write the explanation now:
"""
    return prompt


# ─────────────────────────────────────────────────────────────────────────────
#  Ollama LLM call with retry
# ─────────────────────────────────────────────────────────────────────────────
def _call_ollama(prompt: str) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log.info("Calling Ollama (attempt %d/%d) ...", attempt, MAX_RETRIES)
            response = ollama.chat(
                model    = OLLAMA_MODEL,
                messages = [
                    {
                        "role"   : "system",
                        "content": (
                            "You are a precise industrial-maintenance AI. "
                            "Never fabricate sensor data or scores. "
                            "Respond only with the explanation paragraph — "
                            "no preamble, no headings, no bullet points."
                        ),
                    },
                    {
                        "role"   : "user",
                        "content": prompt,
                    },
                ],
                options = {
                    "temperature" : 0.3,
                    "num_predict" : 350,
                    "top_p"       : 0.9,
                },
            )
            text = response["message"]["content"].strip()
            log.info("Ollama responded (%d chars).", len(text))
            return text

        except Exception as exc:
            log.warning(
                "Ollama attempt %d/%d failed: %s",
                attempt, MAX_RETRIES, exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SEC * attempt)

    log.error("All Ollama retries exhausted — using fallback.")
    return (
        "LLM explanation unavailable (Ollama unreachable or model error). "
        "Please review sensor readings and model scores manually."
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Fast rule-based explanation — no Ollama, instant
# ─────────────────────────────────────────────────────────────────────────────
def _fast_explanation(decision: ThinkerDecision) -> str:
    """
    Instant template-based explanation.
    Used for:
      - healthy / watch states  (never call Ollama)
      - warning / critical within debounce window
    """
    raw  = decision.raw_reading
    mode = decision.failure_mode
    lvl  = decision.risk_level

    # ── healthy / watch ───────────────────────────────────────────────────────
    if lvl in ("healthy", "watch"):
        if raw:
            return (
                f"All parameters within normal operational range. "
                f"Temperature {raw.temperature_C:.1f}°C, "
                f"vibration {raw.vibration_mm_s:.2f} mm/s, "
                f"current {raw.current_A:.1f}A. "
                f"Risk score {decision.risk_score:.0f}/100 — continue monitoring."
            )
        return (
            f"All parameters within normal operational range. "
            f"Risk score {decision.risk_score:.0f}/100."
        )

    # ── failure-mode templates ────────────────────────────────────────────────
    rul_str = (
        f"{decision.rul_hours:.1f}h remaining"
        if decision.rul_hours is not None
        else "RUL unknown"
    )

    if mode == "bearing_wear":
        vib = f"{raw.vibration_mm_s:.2f} mm/s" if raw else "elevated"
        return (
            f"Bearing wear pattern detected on {decision.machine_id}. "
            f"Vibration at {vib} exceeds safe operating limits. "
            f"Continued operation risks bearing seizure and unplanned downtime. "
            f"Schedule bearing inspection within {rul_str}. "
            f"Risk score {decision.risk_score:.0f}/100."
        )

    if mode == "thermal_runaway":
        temp = f"{raw.temperature_C:.1f}°C" if raw else "critically high"
        return (
            f"Thermal runaway risk detected on {decision.machine_id}. "
            f"Temperature at {temp} and trending upward. "
            f"Overheating can cause permanent damage to motor windings and bearings. "
            f"Reduce load immediately and inspect cooling system — {rul_str}. "
            f"Risk score {decision.risk_score:.0f}/100."
        )

    if mode == "cavitation":
        vib = f"{raw.vibration_mm_s:.2f} mm/s" if raw else "elevated"
        return (
            f"Cavitation detected on {decision.machine_id}. "
            f"Vibration spike at {vib} with pressure anomaly indicates vapor bubble collapse. "
            f"Untreated cavitation causes rapid impeller erosion and pump failure. "
            f"Check fluid levels, inlet pressure, and flow conditions — {rul_str}. "
            f"Risk score {decision.risk_score:.0f}/100."
        )

    if mode == "clog":
        curr = f"{raw.current_A:.1f}A" if raw else "elevated"
        return (
            f"Blockage or clog pattern detected on {decision.machine_id}. "
            f"Current draw at {curr} with RPM decline indicates flow restriction. "
            f"Ignoring this risks motor burnout from sustained overload. "
            f"Inspect and clear flow path — {rul_str}. "
            f"Risk score {decision.risk_score:.0f}/100."
        )

    if mode == "minor_warning":
        return (
            f"Minor parameter deviation detected on {decision.machine_id}. "
            f"Sensor values are trending slightly outside normal range. "
            f"No immediate action required but escalation is possible. "
            f"Monitor closely over the next {rul_str}. "
            f"Risk score {decision.risk_score:.0f}/100."
        )

    # ── generic fallback ─────────────────────────────────────────────────────
    return (
        f"{mode.replace('_', ' ').title()} detected on {decision.machine_id}. "
        f"Risk score {decision.risk_score:.0f}/100. "
        f"Estimated {rul_str} before potential failure. "
        f"Recommend inspection."
    )


# ─────────────────────────────────────────────────────────────────────────────
#  ExplainerAgent class
# ─────────────────────────────────────────────────────────────────────────────
class ExplainerAgent:
    """
    Pulls ThinkerDecision objects from thinker_queue.

    Decision logic:
      healthy / watch   → instant fast explanation, no Ollama
      warning           → Ollama once per 60s per machine, fast otherwise
      critical          → Ollama once per 30s per machine, fast otherwise
      emergency         → Ollama once per 10s per machine, fast otherwise

    Pushes Explanation objects to explainer_queue.
    """

    def __init__(
        self,
        thinker_queue:   queue.Queue,
        explainer_queue: queue.Queue,
    ):
        self.thinker_queue   = thinker_queue
        self.explainer_queue = explainer_queue
        self._stop_event     = threading.Event()

        # Per-machine last Ollama call timestamp
        self._last_ollama: dict = {}

        self._verify_ollama()
        log.info("ExplainerAgent initialised — model: %s", OLLAMA_MODEL)

    # ── startup check ─────────────────────────────────────────────────────────
    def _verify_ollama(self) -> None:
        try:
            models      = ollama.list()
            model_names = [m.model for m in models.models]
            if OLLAMA_MODEL not in model_names:
                log.warning(
                    "Model '%s' not found in Ollama. Run:  ollama pull %s",
                    OLLAMA_MODEL, OLLAMA_MODEL,
                )
            else:
                log.info("Ollama model '%s' confirmed available.", OLLAMA_MODEL)
        except Exception as exc:
            log.warning(
                "Could not reach Ollama at %s — %s. "
                "Make sure 'ollama serve' is running.",
                OLLAMA_HOST, exc,
            )

    # ── public API ────────────────────────────────────────────────────────────
    def start(self) -> threading.Thread:
        t = threading.Thread(
            target = self._run,
            name   = "ExplainerAgent",
            daemon = True,
        )
        t.start()
        log.info("ExplainerAgent thread started.")
        return t

    def stop(self) -> None:
        self._stop_event.set()
        log.info("ExplainerAgent stop requested.")

    # ── main loop ─────────────────────────────────────────────────────────────
    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                decision: ThinkerDecision = self.thinker_queue.get(timeout=2)
            except queue.Empty:
                continue

            mid = decision.machine_id
            lvl = decision.risk_level

            # ── Decide: Ollama or fast template ───────────────────────────────
            use_ollama = False

            if lvl in ("warning", "critical", "emergency"):
                cooldown  = OLLAMA_COOLDOWN.get(lvl, 60)
                now       = time.time()
                last_call = self._last_ollama.get(mid, 0)

                if (now - last_call) >= cooldown:
                    use_ollama = True
                    self._last_ollama[mid] = now
                    log.info(
                        "[%s] Ollama triggered — level=%s risk=%.1f",
                        mid, lvl, decision.risk_score or 0.0,
                    )
                else:
                    remaining = int(cooldown - (now - last_call))
                    log.debug(
                        "[%s] Ollama debounced — %ds remaining cooldown",
                        mid, remaining,
                    )

            # ── Generate explanation ──────────────────────────────────────────
            if use_ollama:
                explanation_text = _call_ollama(_build_prompt(decision))
            else:
                explanation_text = _fast_explanation(decision)

            # ── Build and push Explanation object ─────────────────────────────
            explanation = Explanation(
                machine_id       = mid,
                timestamp        = datetime.utcnow().isoformat(),
                severity         = lvl,
                risk_score       = decision.risk_score,
                failure_mode     = decision.failure_mode,
                rul_hours        = decision.rul_hours,
                explanation_text = explanation_text,
                raw_decision     = decision,
            )

            try:
                self.explainer_queue.put_nowait(explanation)
            except queue.Full:
                # Drop oldest to make room
                try:
                    self.explainer_queue.get_nowait()
                except queue.Empty:
                    pass
                self.explainer_queue.put_nowait(explanation)

            log.info(
                "[%s] Explanation ready — method=%s level=%s preview=%.60s",
                mid,
                "ollama" if use_ollama else "template",
                lvl,
                explanation_text,
            )

    # ── private helper ────────────────────────────────────────────────────────
    def _explain(self, decision: ThinkerDecision) -> str:
        prompt = _build_prompt(decision)
        return _call_ollama(prompt)


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone smoke-test  →  python agent/explainer_agent.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("=== ExplainerAgent smoke-test (Ollama llama3.1:8b) ===")

    from shared.contracts import SensorReading

    thinker_q   = queue.Queue()
    explainer_q = queue.Queue()

    agent = ExplainerAgent(
        thinker_queue   = thinker_q,
        explainer_queue = explainer_q,
    )
    agent.start()

    # ── inject one fake decision per risk level ───────────────────────────────
    levels = ["healthy", "watch", "warning", "critical", "emergency"]
    modes  = ["healthy", "healthy", "bearing_wear", "thermal_runaway", "bearing_wear"]

    for lvl, mode in zip(levels, modes):
        ts  = datetime.utcnow().isoformat()
        raw = SensorReading(
            machine_id     = "CNC_01",
            timestamp      = ts,
            temperature_C  = 85.3,
            vibration_mm_s = 5.12,
            rpm            = 1490.0,
            current_A      = 14.2,
            pressure_bar   = 2.1,
            status         = "running",
        )
        decision = ThinkerDecision(
            machine_id     = "CNC_01",
            timestamp      = ts,
            risk_score     = 72.5,
            risk_level     = lvl,
            failure_mode   = mode,
            rul_hours      = 18.5,
            confidence     = 0.87,
            trend_severity = 0.61,
            anomaly_score  = 0.74,
            anomaly_component     = 0.74,
            trend_component       = 0.61,
            deviation_component   = 0.45,
            correlation_component = 0.33,
            persistence_component = 0.50,
            confirmed      = True,
            is_confirmed   = True,
            suppression_reason = None,
            raw_reading    = raw,
        )
        thinker_q.put(decision)
        log.info("Injected decision — level=%s mode=%s", lvl, mode)

    # ── collect results ───────────────────────────────────────────────────────
    collected = 0
    timeout   = 120  # llama3.1:8b can take up to 30s per call

    start = time.time()
    while collected < len(levels) and (time.time() - start) < timeout:
        try:
            exp = explainer_q.get(timeout=5)
            collected += 1
            print(f"\n{'='*60}")
            print(f"Machine  : {exp.machine_id}")
            print(f"Severity : {exp.severity}")
            print(f"Mode     : {exp.failure_mode}")
            print(f"RUL      : {exp.rul_hours}h")
            print(f"Text     :\n{exp.explanation_text}")
        except queue.Empty:
            continue

    log.info("Smoke-test complete — %d/%d explanations received.", collected, len(levels))