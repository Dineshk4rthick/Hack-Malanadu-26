# agent/sensor_agent.py
"""
Sensor Agent — Step 6
Responsibility:
  - Connect to 4 SSE streams on localhost:3000
  - Normalize field names (API quirk: baseline uses short keys, live uses full keys)
  - Maintain rolling buffer (60 readings) per machine
  - Engineer 27 features matching Isolation Forest training
  - Push enriched SensorReading objects into shared queue for Thinker Agent

Threading model:
  - One daemon thread per machine (4 total)
  - All threads write to ONE shared queue → Thinker reads from it
  - If SSE drops, thread sleeps 5s then reconnects (resilient for 36-hr hackathon)
"""

import sys
import os
import json
import time
import math
import threading
import queue
import logging
import pickle
from collections import deque
from datetime import datetime
from typing import Optional

import requests
import numpy as np

# ── Path fix ──────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.config import (
    MACHINES,
    SERVER_BASE_URL,
    SSE_STREAM_PATH,
    ROLLING_WINDOW,
    SENSOR_FIELDS,
    MACHINE_BASELINES,
    BASELINE_STD,
)
from shared.contracts import SensorReading

# ── Logger ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SensorAgent] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("SensorAgent")


# ═════════════════════════════════════════════════════════════════════════════
# FIELD NORMALISATION MAP
# ═════════════════════════════════════════════════════════════════════════════

_FIELD_ALIASES: dict = {
    # short → full
    "temp":     "temperature_C",
    "vib":      "vibration_mm_s",
    "curr":     "current_A",
    "rpm":      "rpm",
    "pressure": "pressure_bar",
    # full → full (identity)
    "temperature_C":  "temperature_C",
    "vibration_mm_s": "vibration_mm_s",
    "current_A":      "current_A",
    "pressure_bar":   "pressure_bar",
}


def _normalize_keys(raw: dict) -> dict:
    out = {}
    for k, v in raw.items():
        out[_FIELD_ALIASES.get(k, k)] = v
    return out


# ═════════════════════════════════════════════════════════════════════════════
# ROLLING BUFFER
# ═════════════════════════════════════════════════════════════════════════════

class _RollingBuffer:
    def __init__(self, window: int = ROLLING_WINDOW):
        self.window = window
        self._buf: deque = deque(maxlen=window)

    def push(self, reading: dict) -> None:
        self._buf.append(reading)

    def __len__(self) -> int:
        return len(self._buf)

    def column(self, field: str) -> list:
        return [r.get(field, float("nan")) for r in self._buf]

    def latest(self) -> dict:
        return self._buf[-1] if self._buf else {}


# ═════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING — 27 features
# ═════════════════════════════════════════════════════════════════════════════

_STD_FLOOR = 1e-6
_SHORT_WIN = 10


def _safe_mean(vals: list) -> float:
    clean = [v for v in vals if not math.isnan(v)]
    return sum(clean) / len(clean) if clean else 0.0


def _safe_std(vals: list) -> float:
    if len(vals) < 2:
        return _STD_FLOOR
    m = _safe_mean(vals)
    variance = sum((v - m) ** 2 for v in vals if not math.isnan(v)) / max(len(vals) - 1, 1)
    return math.sqrt(variance) + _STD_FLOOR


def engineer_features(machine_id: str, buf: _RollingBuffer) -> dict:
    """
    Build the exact 27-feature dict the Isolation Forest scaler expects.

    Feature groups
    ──────────────
    [01-05]  raw sensor values
    [06-10]  rolling-10 mean
    [11-15]  rolling-10 std
    [16-20]  z-score vs rolling-10 window
    [21-25]  rate of change (current − previous)
    [26]     temp/vibration ratio
    [27]     vibration/current ratio

    Total = 5 + 5 + 5 + 5 + 5 + 1 + 1 = 27 ✅
    """
    fields   = SENSOR_FIELDS
    baseline = MACHINE_BASELINES.get(machine_id, {f: 0.0 for f in fields})
    latest   = buf.latest()

    # ── Raw values [1-5] ─────────────────────────────────────────────────────
    raw = {f: latest.get(f, 0.0) for f in fields}

    # ── Rolling window (up to 10 readings) ───────────────────────────────────
    cols = {f: buf.column(f)[-_SHORT_WIN:] for f in fields}

    # [6-10] rolling mean
    rmean = {f: _safe_mean(cols[f]) for f in fields}

    # [11-15] rolling std
    rstd = {f: _safe_std(cols[f]) for f in fields}

    # [16-20] z-score vs rolling window
    zscore = {
        f: (raw[f] - rmean[f]) / rstd[f]
        for f in fields
    }

    # [21-25] rate of change
    roc = {}
    for f in fields:
        col = buf.column(f)
        if len(col) >= 2:
            roc[f] = col[-1] - col[-2]
        else:
            roc[f] = 0.0

    # Cross-sensor ratios
    temp_vib_ratio = raw["temperature_C"] / max(raw["vibration_mm_s"], 0.01)
    vib_curr_ratio = raw["vibration_mm_s"] / max(raw["current_A"], 0.01)

    # ── Assemble ordered feature dict (27 total) ──────────────────────────────
    features = {}

    # [1-5] raw
    for f in fields:
        features[f"raw_{f}"] = raw[f]

    # [6-10] rolling mean
    for f in fields:
        features[f"mean_{f}"] = rmean[f]

    # [11-15] rolling std
    for f in fields:
        features[f"std_{f}"] = rstd[f]

    # [16-20] z-score
    for f in fields:
        features[f"z_{f}"] = zscore[f]

    # [21-25] rate of change
    for f in fields:
        features[f"roc_{f}"] = roc[f]

    # [26] temp/vib ratio
    features["ratio_temp_vib"] = temp_vib_ratio

    # [27] vib/current ratio
    features["ratio_vib_curr"] = vib_curr_ratio

    # hour_sin and hour_cos REMOVED — not in trained scaler (caused 29 feature bug)

    # Sanity: replace any NaN/Inf with 0
    for k in features:
        v = features[k]
        if math.isnan(v) or math.isinf(v):
            features[k] = 0.0

    return features


# ═════════════════════════════════════════════════════════════════════════════
# ISOLATION FOREST INFERENCE
# ═════════════════════════════════════════════════════════════════════════════

_if_cache: dict = {}


def _load_if_model(machine_id: str):
    if machine_id in _if_cache:
        return _if_cache[machine_id]

    base = os.path.join(
        os.path.dirname(__file__), "..", "models", "isolation_forest"
    )
    model_path  = os.path.join(base, f"{machine_id}_model.pkl")
    scaler_path = os.path.join(base, f"{machine_id}_scaler.pkl")

    with open(model_path,  "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    _if_cache[machine_id] = (model, scaler)
    log.info("Loaded IF model for %s", machine_id)
    return model, scaler


def _anomaly_score(machine_id: str, features: dict) -> float:
    """
    Returns anomaly score in [0, 1].
    Higher = more anomalous.
    """
    try:
        model, scaler = _load_if_model(machine_id)
        vec = np.array(list(features.values())).reshape(1, -1)
        vec_scaled = scaler.transform(vec)
        raw = model.score_samples(vec_scaled)[0]
        # Map raw IF score to 0-1 via sigmoid
        score = 1.0 / (1.0 + math.exp(10 * (raw + 0.1)))
        return round(float(np.clip(score, 0.0, 1.0)), 4)
    except Exception as e:
        log.warning("IF score failed for %s: %s", machine_id, e)
        return 0.0


# ═════════════════════════════════════════════════════════════════════════════
# SSE READER
# ═════════════════════════════════════════════════════════════════════════════

def _sse_stream_url(machine_id: str) -> str:
    return f"{SERVER_BASE_URL}{SSE_STREAM_PATH}/{machine_id}"


def _parse_sse_line(line: str) -> Optional[dict]:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload:
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def _stream_machine(
    machine_id: str,
    out_queue: queue.Queue,
    stop_event: threading.Event,
) -> None:
    buf = _RollingBuffer(ROLLING_WINDOW)
    url = _sse_stream_url(machine_id)
    seq = 0

    log.info("[%s] Starting SSE stream → %s", machine_id, url)

    while not stop_event.is_set():
        try:
            with requests.get(url, stream=True, timeout=30) as resp:
                resp.raise_for_status()
                log.info("[%s] SSE connected (HTTP %s)", machine_id, resp.status_code)

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if stop_event.is_set():
                        break

                    parsed = _parse_sse_line(raw_line)
                    if parsed is None:
                        continue

                    # 1. Normalise field names
                    reading = _normalize_keys(parsed)

                    # 2. Update rolling buffer
                    buf.push(reading)
                    seq += 1

                    # 3. Need at least 2 readings for ROC
                    if len(buf) < 2:
                        continue

                    # 4. Engineer features
                    features = engineer_features(machine_id, buf)

                    # 5. Isolation Forest anomaly score
                    anomaly_score = _anomaly_score(machine_id, features)

                    # 6. Build SensorReading contract
                    sensor_reading = SensorReading(
                        machine_id     = machine_id,
                        timestamp      = reading.get("timestamp", datetime.utcnow().isoformat()),
                        temperature_C  = reading.get("temperature_C", 0.0),
                        vibration_mm_s = reading.get("vibration_mm_s", 0.0),
                        current_A      = reading.get("current_A", 0.0),
                        rpm            = reading.get("rpm", 0.0),
                        pressure_bar   = reading.get("pressure_bar", 0.0),
                        status         = reading.get("status", "running"),
                        features       = features,
                        anomaly_score  = anomaly_score,
                        seq            = seq,
                    )

                    # 7. Enqueue for Thinker Agent
                    try:
                        out_queue.put_nowait(sensor_reading)
                    except queue.Full:
                        try:
                            out_queue.get_nowait()
                        except queue.Empty:
                            pass
                        out_queue.put_nowait(sensor_reading)

                    if seq % 60 == 0:
                        log.info(
                            "[%s] seq=%d  anomaly=%.3f  T=%.1f°C  V=%.2fmm/s",
                            machine_id, seq, anomaly_score,
                            reading.get("temperature_C", 0),
                            reading.get("vibration_mm_s", 0),
                        )

        except requests.exceptions.RequestException as e:
            log.warning("[%s] SSE error: %s — reconnecting in 5s", machine_id, e)
            time.sleep(5)
        except Exception as e:
            log.error("[%s] Unexpected error: %s — reconnecting in 5s", machine_id, e)
            time.sleep(5)

    log.info("[%s] Stream thread exiting cleanly.", machine_id)


# ═════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═════════════════════════════════════════════════════════════════════════════

class SensorAgent:
    """
    Manages 4 SSE reader threads and exposes a single Queue[SensorReading]
    that the Thinker Agent consumes.

    Usage
    ─────
        agent = SensorAgent()
        agent.start()
        while True:
            reading = agent.queue.get()
            process(reading)
    """

    def __init__(self, max_queue_size: int = 200):
        self.queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._stop  = threading.Event()
        self._threads = []

    def start(self) -> None:
        for machine_id in MACHINES:
            t = threading.Thread(
                target=_stream_machine,
                args=(machine_id, self.queue, self._stop),
                name=f"sensor-{machine_id}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
            log.info("Started thread for %s", machine_id)

    def stop(self) -> None:
        self._stop.set()

    def is_alive(self) -> bool:
        return any(t.is_alive() for t in self._threads)


# ═════════════════════════════════════════════════════════════════════════════
# STANDALONE SMOKE TEST
# Run: python agent/sensor_agent.py
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import signal

    agent = SensorAgent()
    agent.start()

    received: dict = {m: 0 for m in MACHINES}
    stop_flag = threading.Event()

    def _sigint(sig, frame):
        print("\n[main] Ctrl-C — stopping …")
        stop_flag.set()
        agent.stop()

    signal.signal(signal.SIGINT, _sigint)
    print("Listening … press Ctrl-C to stop\n")

    while not stop_flag.is_set():
        try:
            reading: SensorReading = agent.queue.get(timeout=2.0)
            received[reading.machine_id] += 1
            c = received[reading.machine_id]
            if c <= 5 or c % 30 == 0:
                print(
                    f"  [{reading.machine_id}] #{c:4d}  "
                    f"T={reading.temperature_C:5.1f}°C  "
                    f"V={reading.vibration_mm_s:5.2f}mm/s  "
                    f"anomaly={reading.anomaly_score:.3f}  "
                    f"features={len(reading.features)}"
                )
        except queue.Empty:
            continue

    print("\n[main] Totals:", received)