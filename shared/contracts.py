# shared/contracts.py
# Data contracts (dataclasses) flowing between all agents

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime

# ═════════════════════════════════════════════════════════════════════════════
# SENSOR AGENT → output
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class SensorReading:
    """Raw + enriched reading from SSE stream — produced by Sensor Agent."""
    machine_id:     str
    timestamp:      str
    temperature_C:  float
    vibration_mm_s: float
    rpm:            float
    current_A:      float
    status:         str
    pressure_bar:   float = 0.0
    features:       Dict  = field(default_factory=dict)
    anomaly_score:  float = 0.0
    seq:            int   = 0

    def to_dict(self) -> Dict:
        return {
            "machine_id":     self.machine_id,
            "timestamp":      self.timestamp,
            "temperature_C":  self.temperature_C,
            "vibration_mm_s": self.vibration_mm_s,
            "rpm":            self.rpm,
            "current_A":      self.current_A,
            "pressure_bar":   self.pressure_bar,
            "status":         self.status,
            "anomaly_score":  self.anomaly_score,
            "seq":            self.seq,
        }

    @staticmethod
    def from_dict(data: Dict) -> "SensorReading":
        return SensorReading(
            machine_id     = data["machine_id"],
            timestamp      = data["timestamp"],
            temperature_C  = data["temperature_C"],
            vibration_mm_s = data["vibration_mm_s"],
            rpm            = data["rpm"],
            current_A      = data["current_A"],
            status         = data["status"],
            pressure_bar   = data.get("pressure_bar", 0.0),
            features       = data.get("features", {}),
            anomaly_score  = data.get("anomaly_score", 0.0),
            seq            = data.get("seq", 0),
        )

# ═════════════════════════════════════════════════════════════════════════════
# SENSOR AGENT → engineered features block
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class EngineeredFeatures:
    """ML-ready feature vector produced by Sensor Agent."""
    machine_id: str

# ═════════════════════════════════════════════════════════════════════════════
# ML MODEL → outputs
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class AnomalyResult:
    """Output from Isolation Forest model."""
    machine_id:    str
    anomaly_score: float
    is_anomaly:    bool
    timestamp:     str = ""

@dataclass
class TrendResult:
    """Output from TrendDetector + FailureClassifier."""
    machine_id:     str
    failure_mode:   str
    confidence:     float
    rul_hours:      float
    trend_severity: float
    timestamp:      str = ""

# ═════════════════════════════════════════════════════════════════════════════
# THINKER AGENT → output
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class ThinkerDecision:
    """
    Decision produced by Thinker Agent after EWMA smoothing,
    confirmation window (3/5) and debounce checks.
    """
    machine_id:     str
    timestamp:      str
    risk_score:     float
    risk_level:     str
    failure_mode:   str
    rul_hours:      float
    confidence:     float
    trend_severity: float
    anomaly_score:  float
    # Risk score components
    anomaly_component:     float = 0.0
    trend_component:       float = 0.0
    deviation_component:   float = 0.0
    correlation_component: float = 0.0
    persistence_component: float = 0.0
    # Confirmation / suppression
    is_confirmed:       bool            = False
    confirmed:          bool            = False
    suppression_reason: Optional[str]   = None
    raw_reading:        Optional[SensorReading] = None

# ═════════════════════════════════════════════════════════════════════════════
# EXPLAINER AGENT → output  (single clean definition)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Explanation:
    """Plain English explanation from Explainer Agent."""
    machine_id:       str
    timestamp:        str
    severity:         str           # healthy|watch|warning|critical|emergency
    risk_score:       Optional[float]
    failure_mode:     str
    rul_hours:        Optional[float]
    explanation_text: str           # plain-English string
    raw_decision:     Any = field(default=None, repr=False)

# ═════════════════════════════════════════════════════════════════════════════
# ACTION AGENT → output
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class AlertAction:
    """Action to take, decided by Action Agent."""
    machine_id:         str
    timestamp:          str
    risk_score:         float
    risk_level:         str
    should_alert:       bool
    should_schedule:    bool
    should_shutdown:    bool
    alert_reason:       str
    explanation:        Explanation
    posted_alert:       bool = False
    posted_maintenance: bool = False

# ═════════════════════════════════════════════════════════════════════════════
# ACTION AGENT → POST payloads
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class AlertPayload:
    """Payload POSTed to POST /alert"""
    machine_id:   str
    reason:       str       # server requires "reason" field exactly
    risk_level:   str
    risk_score:   float
    failure_mode: str
    rul_hours:    float
    priority:     int

    def to_dict(self) -> Dict:
        return {
            "machine_id":   self.machine_id,
            "reason":       self.reason,
            "risk_level":   self.risk_level,
            "risk_score":   self.risk_score,
            "failure_mode": self.failure_mode,
            "rul_hours":    self.rul_hours,
            "priority":     self.priority,
        }

@dataclass
class MaintenancePayload:
    """Payload POSTed to POST /schedule-maintenance"""
    machine_id:         str
    scheduled_at:       str
    failure_mode:       str
    rul_hours:          float
    recommended_action: str
    priority:           int

    def to_dict(self) -> Dict:
        return {
            "machine_id":          self.machine_id,
            "scheduled_at":        self.scheduled_at,
            "failure_mode":        self.failure_mode,
            "rul_hours":           self.rul_hours,
            "recommended_action":  self.recommended_action,
            "priority":            self.priority,
        }

# ═════════════════════════════════════════════════════════════════════════════
# DASHBOARD AGENT → machine state snapshot
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class MachineState:
    """Latest known state of one machine — held by Dashboard Agent."""
    machine_id:     str
    last_updated:   str           = ""
    risk_score:     float         = 0.0
    risk_level:     str           = "healthy"
    failure_mode:   str           = "healthy"
    rul_hours:      float         = 999.0
    anomaly_score:  float         = 0.0
    temperature_C:  float         = 0.0
    vibration_mm_s: float         = 0.0
    current_A:      float         = 0.0
    rpm:            float         = 0.0
    pressure_bar:   float         = 0.0
    alert_count:    int           = 0
    last_alert:     Optional[str] = None
    history:        List[Dict]    = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "machine_id":    self.machine_id,
            "last_updated":  self.last_updated,
            "risk_score":    self.risk_score,
            "risk_level":    self.risk_level,
            "failure_mode":  self.failure_mode,
            "rul_hours":     self.rul_hours,
            "anomaly_score": self.anomaly_score,
            "temperature_C": self.temperature_C,
            "vibration_mm_s":self.vibration_mm_s,
            "current_A":     self.current_A,
            "rpm":           self.rpm,
            "pressure_bar":  self.pressure_bar,
            "alert_count":   self.alert_count,
            "last_alert":    self.last_alert,
        }