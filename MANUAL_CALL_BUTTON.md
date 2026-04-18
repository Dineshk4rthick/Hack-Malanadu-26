# Manual Emergency Call Button

## Overview

A new **Emergency Call Button** has been added to the dashboard that allows operators to manually trigger a Twilio call to the admin at any time, regardless of current risk scores.

## Location

The button is fixed at the bottom of the dashboard screen, always visible and accessible.

## Features

### Visual Design
- **Red gradient button** with phone icon (📞)
- **Animated icon** - phone rings continuously to draw attention
- **Fixed position** - Always visible at bottom of screen
- **Status indicator** - Shows call progress and results

### Functionality

#### Button States
1. **Ready** - Red button with "Emergency Call Admin" text
2. **Calling** - Disabled with "Calling..." text
3. **Success** - Green status message with call SID
4. **Error** - Red status message with error details

#### Call Behavior
- **Immediate call** - No confirmation dialog (emergency use)
- **30-second cooldown** - Button disabled for 30s after successful call
- **5-second cooldown** - Button re-enabled after 5s on error
- **Auto-hide status** - Status message fades after cooldown

### Call Message

When triggered, the admin receives:

> "Emergency alert! Manual call triggered from dashboard. Highest risk machine: [MACHINE_ID] with risk score [SCORE]. Failure mode: [MODE]. Remaining useful life: [RUL] hours. Please check the dashboard immediately at localhost:5000."

The message includes context about the highest-risk machine currently in the system.

## API Endpoint

### POST /api/emergency-call

**Request:**
```json
{
  "reason": "Manual emergency call from dashboard",
  "timestamp": "2026-04-18T10:30:00Z"
}
```

**Response (Success):**
```json
{
  "success": true,
  "call_sid": "CA1234567890abcdef",
  "message": "Emergency call initiated successfully",
  "machine": "CNC_01",
  "risk_score": 75.5,
  "timestamp": "2026-04-18T10:30:00Z"
}
```

**Response (Error):**
```json
{
  "success": false,
  "error": "Twilio SDK not installed. Run: pip install twilio"
}
```

## Usage

### From Dashboard
1. Open dashboard: http://localhost:5000
2. Scroll to bottom (or button is always visible)
3. Click **"Emergency Call Admin"** button
4. Call is initiated immediately
5. Status message shows result
6. Button re-enables after cooldown

### From Code
```javascript
// Trigger emergency call programmatically
fetch("/api/emergency-call", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    reason: "Custom reason here",
    timestamp: new Date().toISOString()
  })
})
.then(res => res.json())
.then(data => console.log(data));
```

## Technical Details

### Frontend (JavaScript)
- **Function**: `makeEmergencyCall()`
- **Location**: `dashboard/templates/index.html`
- **Behavior**:
  1. Disables button
  2. Shows "Calling..." status
  3. POSTs to `/api/emergency-call`
  4. Displays result
  5. Re-enables after cooldown

### Backend (Python)
- **Route**: `@app.route("/api/emergency-call", methods=["POST"])`
- **Location**: `dashboard/dashboard_agent.py`
- **Behavior**:
  1. Imports Twilio client
  2. Finds highest-risk machine
  3. Builds alert message
  4. Makes Twilio call
  5. Returns result with call SID

### Integration
- Uses same Twilio credentials from `TWILIO_CONFIG`
- Calls same admin phone number
- Logs to same logger (`[Dashboard]`)
- No interference with automatic alerts

## Security Considerations

### Current Implementation
- **No authentication** - Anyone with dashboard access can trigger
- **No rate limiting** - Only 30s cooldown per browser
- **No audit log** - Only server logs

### Recommended for Production
1. **Add authentication**:
   ```python
   @app.route("/api/emergency-call", methods=["POST"])
   @require_auth  # Add auth decorator
   def api_emergency_call():
       # ...
   ```

2. **Add rate limiting**:
   ```python
   from flask_limiter import Limiter
   limiter = Limiter(app, key_func=get_remote_address)
   
   @limiter.limit("3 per minute")
   @app.route("/api/emergency-call", methods=["POST"])
   def api_emergency_call():
       # ...
   ```

3. **Add audit logging**:
   ```python
   # Log to database
   audit_log.create({
       "action": "emergency_call",
       "user": current_user.id,
       "ip": request.remote_addr,
       "timestamp": datetime.utcnow(),
       "call_sid": call.sid
   })
   ```

4. **Add confirmation dialog**:
   ```javascript
   function makeEmergencyCall() {
     if (!confirm("Trigger emergency call to admin?")) {
       return;
     }
     // ... proceed with call
   }
   ```

## Styling

### CSS Classes
- `.emergency-call-bar` - Fixed bottom bar container
- `.call-btn` - Main button styling
- `.call-btn:hover` - Hover effect
- `.call-btn:disabled` - Disabled state
- `.call-btn-icon` - Animated phone icon
- `.call-status` - Status message container
- `.call-status.success` - Success state (green)
- `.call-status.error` - Error state (red)

### Customization

Change button color:
```css
.call-btn {
  background: linear-gradient(135deg, #0066ff 0%, #0044cc 100%);
  border-color: rgba(0,102,255,0.5);
}
```

Change position:
```css
.emergency-call-bar {
  top: 0;  /* Move to top */
  bottom: auto;
}
```

Remove animation:
```css
.call-btn-icon {
  animation: none;
}
```

## Testing

### Manual Test
1. Start system: `python agent/main.py`
2. Open dashboard: http://localhost:5000
3. Click emergency call button
4. Verify:
   - Button shows "Calling..."
   - Status shows "Initiating emergency call..."
   - Phone receives call
   - Status shows success with SID
   - Button re-enables after 30s

### API Test
```bash
curl -X POST http://localhost:5000/api/emergency-call \
  -H "Content-Type: application/json" \
  -d '{"reason":"Test call","timestamp":"2026-04-18T10:30:00Z"}'
```

Expected response:
```json
{
  "success": true,
  "call_sid": "CA...",
  "message": "Emergency call initiated successfully",
  "machine": "CNC_01",
  "risk_score": 45.2,
  "timestamp": "2026-04-18T10:30:00Z"
}
```

### Error Scenarios

**Twilio not installed:**
```json
{
  "success": false,
  "error": "Twilio SDK not installed. Run: pip install twilio"
}
```

**Invalid credentials:**
```json
{
  "success": false,
  "error": "Unable to create record: Authenticate"
}
```

**Network error:**
```json
{
  "success": false,
  "error": "Connection timeout"
}
```

## Troubleshooting

### Button Not Visible
- Check browser console for JavaScript errors
- Verify HTML template loaded correctly
- Check CSS for `display: none` overrides

### Call Not Working
- Verify Twilio credentials in `shared/config.py`
- Check admin phone number format (E.164)
- Verify Twilio account has credits
- Check server logs for errors

### Button Stays Disabled
- Refresh page to reset state
- Check browser console for JavaScript errors
- Verify API endpoint is responding

### Status Not Showing
- Check `call-status` element exists
- Verify JavaScript is updating display style
- Check for CSS conflicts

## Logs

### Successful Call
```
[Dashboard] WARNING MANUAL EMERGENCY CALL — Triggered from dashboard | 
SID: CA1234567890abcdef | To: +14155551234 | Highest risk: CNC_01 (75.5)
```

### Failed Call
```
[Dashboard] ERROR Emergency call failed: Unable to create record: Authenticate
```

## Future Enhancements

Potential improvements:
- [ ] Add confirmation dialog
- [ ] Add reason input field
- [ ] Support calling specific machines
- [ ] Add call history log
- [ ] Add user authentication
- [ ] Add rate limiting
- [ ] Add SMS option
- [ ] Add call recording
- [ ] Add callback webhook
- [ ] Add multi-admin support

## Summary

The manual emergency call button provides a quick way for operators to escalate issues immediately, without waiting for automatic thresholds. It's designed for true emergencies where human judgment determines the need for immediate admin notification.

**Key Benefits:**
- ✅ Instant access - Always visible
- ✅ One-click operation - No confirmation needed
- ✅ Context-aware - Includes highest-risk machine info
- ✅ Visual feedback - Clear status messages
- ✅ Cooldown protection - Prevents accidental spam
- ✅ Same infrastructure - Uses existing Twilio setup

**Use Cases:**
- Operator notices unusual behavior not caught by algorithms
- Multiple machines showing concerning patterns
- External factors (power issues, environmental changes)
- Preventive escalation before thresholds are reached
- Testing alert system functionality
