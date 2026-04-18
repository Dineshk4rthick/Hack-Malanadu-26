# Twilio Alert Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    PREDICTIVE MAINTENANCE SYSTEM                 │
└─────────────────────────────────────────────────────────────────┘

┌──────────────┐
│ Hackathon    │  SSE Stream (sensor data)
│ Server       │─────────────────────┐
│ :3000        │                     │
└──────────────┘                     ▼
                            ┌─────────────────┐
                            │  SensorAgent    │
                            │  (reads stream) │
                            └────────┬────────┘
                                     │ SensorReading
                                     ▼
                            ┌─────────────────┐
                            │  ThinkerAgent   │
                            │  (risk scoring) │
                            └────────┬────────┘
                                     │ ThinkerDecision
                         ┌───────────┴───────────┐
                         │                       │
                         ▼                       ▼
              ┌──────────────────┐    ┌──────────────────┐
              │ TwilioAlertAgent │    │ ExplainerAgent   │
              │ (NEW!)           │    │                  │
              └────────┬─────────┘    └────────┬─────────┘
                       │                       │
                       │                       ▼
                       │              ┌─────────────────┐
                       │              │  ActionAgent    │
                       │              │                 │
                       │              └────────┬────────┘
                       │                       │
                       │                       ▼
                       │              ┌─────────────────┐
                       │              │ DashboardAgent  │
                       │              │ :5000           │
                       │              └─────────────────┘
                       │
                       ▼
              ┌──────────────────┐
              │   Twilio API     │
              │   (phone call)   │
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │  Admin Phone     │
              │  +1234567890     │
              └──────────────────┘
```

## Data Flow

### Normal Operation
```
Sensor Reading → Risk Calculation → Monitoring
     (1s)            (1s)              (1s)
```

### Alert Trigger
```
Risk > 50 detected
       ↓
Add to history buffer (timestamp, score)
       ↓
Wait for more readings...
       ↓
Check: Last 10 seconds all > 50?
       ↓ YES
Check: Debounce expired? (5 min since last call)
       ↓ YES
Check: Not already alerted?
       ↓ YES
┌──────────────────────────────────────┐
│  TRIGGER TWILIO CALL                 │
│  - Build message                     │
│  - Call Twilio API                   │
│  - Record alert timestamp            │
│  - Set high-risk flag                │
└──────────────────────────────────────┘
       ↓
Admin receives call
       ↓
Continue monitoring...
```

## Component Details

### TwilioAlertAgent

```python
class TwilioAlertAgent:
    ├── __init__()
    │   ├── Initialize Twilio client
    │   ├── Create per-machine state trackers
    │   └── Setup thread control
    │
    ├── start()
    │   └── Launch monitoring thread
    │
    ├── _run()  [Main Loop]
    │   ├── Get ThinkerDecision from queue
    │   └── Process each decision
    │
    ├── _process_decision()
    │   ├── Add risk score to history
    │   ├── Check if threshold exceeded
    │   └── Trigger alert if needed
    │
    └── _trigger_alert()
        ├── Build alert message
        ├── Make Twilio call
        └── Record alert timestamp
```

### Per-Machine State

```python
class _MachineAlertState:
    ├── machine_id: str
    ├── risk_history: deque[(timestamp, score)]  # Last 20 readings
    ├── last_alert_time: float                   # Unix timestamp
    └── in_high_risk_state: bool                 # Currently alerting?
```

## Timing Diagram

```
Time:  0s    1s    2s    3s    4s    5s    6s    7s    8s    9s   10s   11s
       │     │     │     │     │     │     │     │     │     │     │     │
Risk:  45    52    55    58    60    62    65    68    70    72    75    78
       │     │     │     │     │     │     │     │     │     │     │     │
State: OK    ▲─────────────────────────────────────────────────────▲     │
             │                                                      │     │
             └─ Risk crosses 50                                    │     │
                                                                    │     │
                                                    10s elapsed ────┘     │
                                                    TRIGGER CALL          │
                                                                          │
                                                    Debounce starts ──────┘
                                                    (5 min cooldown)
```

## State Machine

```
┌─────────────┐
│   NORMAL    │  risk ≤ 50
│  (Healthy)  │
└──────┬──────┘
       │ risk > 50
       ▼
┌─────────────┐
│  WATCHING   │  risk > 50, but < 10s
│ (Buffering) │
└──────┬──────┘
       │ 10s elapsed, all readings > 50
       ▼
┌─────────────┐
│  ALERTING   │  Call triggered
│ (High Risk) │
└──────┬──────┘
       │ risk drops ≤ 50
       ▼
┌─────────────┐
│  COOLDOWN   │  5 min debounce
│  (Debounce) │
└──────┬──────┘
       │ 5 min elapsed
       ▼
┌─────────────┐
│   NORMAL    │  Ready for next alert
└─────────────┘
```

## Configuration Flow

```
shared/config.py
    │
    ├─ TWILIO_CONFIG
    │   ├─ account_sid ──────────┐
    │   ├─ auth_token ───────────┤
    │   ├─ twilio_phone ─────────┤
    │   ├─ admin_phone ──────────┤
    │   ├─ risk_threshold ───────┤
    │   ├─ duration_seconds ─────┤
    │   └─ debounce_seconds ─────┤
    │                             │
    ▼                             │
agent/twilio_alert_agent.py       │
    │                             │
    ├─ Import TWILIO_CONFIG ◄─────┘
    │
    ├─ Initialize Twilio Client
    │   └─ Client(account_sid, auth_token)
    │
    └─ Monitor with thresholds
        ├─ risk_threshold
        ├─ duration_seconds
        └─ debounce_seconds
```

## Thread Architecture

```
Main Thread
    │
    ├─ SensorAgent Thread
    │
    ├─ ThinkerAgent Thread
    │   │
    │   └─ Produces: ThinkerDecision → Queue
    │                                     │
    │                    ┌────────────────┴────────────────┐
    │                    │                                  │
    ├─ TwilioAlertAgent Thread                             │
    │   │                                                   │
    │   ├─ Consumes: ThinkerDecision ◄────────────────────┘
    │   │
    │   ├─ Check thresholds
    │   │
    │   └─ Make Twilio API call (blocking, ~2s)
    │
    ├─ ExplainerAgent Thread
    │
    ├─ ActionAgent Thread
    │
    ├─ PredictorAgent Thread
    │
    └─ DashboardAgent Thread
```

## Error Handling

```
┌─────────────────────┐
│ ThinkerDecision     │
│ received            │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│ Process decision    │
└──────┬──────────────┘
       │
       ├─ Exception? ──► Log error, continue
       │
       ▼
┌─────────────────────┐
│ Check threshold     │
└──────┬──────────────┘
       │
       ├─ Not exceeded ──► Continue monitoring
       │
       ▼
┌─────────────────────┐
│ Trigger alert       │
└──────┬──────────────┘
       │
       ├─ Twilio unavailable? ──► Log warning, continue
       │
       ├─ API error? ──► Log error, continue
       │
       ├─ Network error? ──► Log error, continue
       │
       └─ Success ──► Log info, record timestamp
```

## Performance Characteristics

```
┌──────────────────────┬──────────────────────────────┐
│ Metric               │ Value                        │
├──────────────────────┼──────────────────────────────┤
│ Memory per machine   │ ~1 KB (20 readings)          │
│ CPU usage            │ <0.1% (queue polling)        │
│ Network calls        │ Only on alert (~1/5min)      │
│ Detection latency    │ <100ms from risk update      │
│ Alert latency        │ 10s (by design)              │
│ Call duration        │ ~30s (Twilio TTS)            │
│ Debounce period      │ 5 min (configurable)         │
└──────────────────────┴──────────────────────────────┘
```

## Integration Points

```
┌─────────────────────────────────────────────────────────┐
│                    Integration Points                    │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  1. Queue Consumer                                       │
│     ├─ Reads from: thinker_agent.queue                  │
│     ├─ Message type: ThinkerDecision                    │
│     └─ Non-blocking: Uses timeout                       │
│                                                          │
│  2. Configuration                                        │
│     ├─ Source: shared/config.py                         │
│     ├─ Key: TWILIO_CONFIG                               │
│     └─ Hot-reload: No (requires restart)                │
│                                                          │
│  3. Logging                                              │
│     ├─ Logger name: "TwilioAlert"                       │
│     ├─ Level: INFO                                      │
│     └─ Format: Standard project format                  │
│                                                          │
│  4. Lifecycle                                            │
│     ├─ Start: main.py calls agent.start()               │
│     ├─ Stop: main.py calls agent.stop()                 │
│     └─ Shutdown: Graceful via threading.Event           │
│                                                          │
│  5. External API                                         │
│     ├─ Service: Twilio REST API                         │
│     ├─ Endpoint: /Calls.json                            │
│     └─ Auth: Basic (account_sid, auth_token)            │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## Deployment Checklist

```
□ Install Twilio SDK
  └─ pip install twilio

□ Configure credentials
  ├─ Update TWILIO_CONFIG in shared/config.py
  └─ Or use environment variables

□ Set admin phone number
  ├─ Run: python setup_twilio.py
  └─ Or edit config manually

□ Test standalone
  └─ python agent/twilio_alert_agent.py

□ Verify Twilio account
  ├─ Check credits
  ├─ Verify phone number
  └─ Test with trial account

□ Start system
  └─ python agent/main.py

□ Monitor logs
  └─ Look for "TwilioAlertAgent started"

□ Test end-to-end
  ├─ Wait for high risk
  └─ Verify call received
```
