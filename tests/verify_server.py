"""
Step 2K: Verify Python-to-Server Connectivity
Run: python tests/verify_server.py
Expected: All 6 checks PASS
"""

import requests
import json
import time
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SERVER_URL = "http://localhost:3000"
MACHINES = ["CNC_01", "CNC_02", "PUMP_03", "CONVEYOR_04"]

passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        print(f"  PASS: {name}")
        if detail:
            print(f"          {detail}")
        passed += 1
    else:
        print(f"  FAIL: {name}")
        if detail:
            print(f"          {detail}")
        failed += 1


print("=" * 60)
print("PREDICTIVE MAINTENANCE AGENT - SERVER VERIFICATION")
print("=" * 60)

# --------------------------------------------------
# Check 1: Server is running
# --------------------------------------------------
print("\n[1/6] Server Connectivity")
try:
    resp = requests.get(f"{SERVER_URL}/machines", timeout=5)
    check("Server reachable", resp.status_code == 200,
          f"Status: {resp.status_code}")
except requests.ConnectionError:
    check("Server reachable", False,
          "Cannot connect. Is the server running on localhost:3000?")
    print("\n    Server not running. Start it first:")
    print("   cd malendau-hackathon && npm start")
    sys.exit(1)

# --------------------------------------------------
# Check 2: All 4 machines listed
# --------------------------------------------------
print("\n[2/6] Machine Listing")
machines_data = resp.json()
machine_ids = machines_data.get("machines", [])
baselines = machines_data.get("baselines", {})

check("All 4 machines present",
      set(machine_ids) == set(MACHINES),
      f"Found: {machine_ids}")

for mid in machine_ids:
    b = baselines.get(mid, {})
    print(f"          {mid}: temp={b.get('temp')}C, "
          f"vib={b.get('vib')}mm/s, "
          f"rpm={b.get('rpm')}, "
          f"current={b.get('current')}A")

# --------------------------------------------------
# Check 3: Historical data available for all machines
# --------------------------------------------------
print("\n[3/6] Historical Data")
for machine_id in MACHINES:
    resp = requests.get(f"{SERVER_URL}/history/{machine_id}", timeout=30)
    response_data = resp.json()

    # Server returns {"machine_id": "...", "count": N, "readings": [...]}
    readings = response_data.get("readings", [])
    count = len(readings)

    check(f"{machine_id} history",
          count > 9000,
          f"{count} readings (expect ~10,080)")

    # Verify schema of first reading
    if count > 0:
        sample = readings[0]
        required_keys = {"machine_id", "timestamp", "temperature_C",
                         "vibration_mm_s", "rpm", "current_A", "status"}
        has_all = required_keys.issubset(set(sample.keys()))
        if not has_all:
            missing = required_keys - set(sample.keys())
            print(f"          WARNING: Missing keys: {missing}")
        else:
            print(f"          Schema OK: {list(sample.keys())}")

# --------------------------------------------------
# Check 4: SSE stream delivers live data
# --------------------------------------------------
print("\n[4/6] Live SSE Stream (testing CNC_01, 3 seconds)")
try:
    resp = requests.get(f"{SERVER_URL}/stream/CNC_01",
                        stream=True, timeout=5)
    readings = []
    start = time.time()
    for line in resp.iter_lines():
        if time.time() - start > 3:
            break
        if line:
            decoded = line.decode("utf-8")
            if decoded.startswith("data:"):
                json_str = decoded[5:].strip()
                reading = json.loads(json_str)
                readings.append(reading)
    resp.close()
    check("SSE stream working",
          len(readings) >= 2,
          f"Received {len(readings)} readings in 3 seconds")
    if readings:
        r = readings[-1]
        print(f"          Sample: temp={r.get('temperature_C', 'N/A')}C, "
              f"vib={r.get('vibration_mm_s', 'N/A')}mm/s, "
              f"rpm={r.get('rpm', 'N/A')}, "
              f"status={r.get('status', 'N/A')}")
except Exception as e:
    check("SSE stream working", False, str(e))

# --------------------------------------------------
# Check 5: POST /alert works
# --------------------------------------------------
print("\n[5/6] Alert Endpoint")
test_alert = {
    "machine_id": "CNC_01",
    "reason": "Test alert from verify_server.py - please ignore",
    "reading": {"temperature_C": 99.9, "vibration_mm_s": 5.0}
}
try:
    resp = requests.post(f"{SERVER_URL}/alert", json=test_alert, timeout=5)
    result = resp.json()
    check("POST /alert accepted",
          resp.status_code == 200 or resp.status_code == 201,
          f"Response: {json.dumps(result)}")
except Exception as e:
    check("POST /alert accepted", False, str(e))

# --------------------------------------------------
# Check 6: GET /alerts returns data
# --------------------------------------------------
print("\n[6/6] Alerts Retrieval")
try:
    resp = requests.get(f"{SERVER_URL}/alerts", timeout=5)
    response_data = resp.json()
    alerts = response_data.get("alerts", [])
    count = response_data.get("count", 0)
    check("GET /alerts works",
          resp.status_code == 200 and isinstance(alerts, list),
          f"Total alerts: {count}")
except Exception as e:
    check("GET /alerts works", False, str(e))
# --------------------------------------------------
# Summary
# --------------------------------------------------
print("\n" + "=" * 60)
total = passed + failed
print(f"RESULTS: {passed}/{total} checks passed")
if failed == 0:
    print("ALL CHECKS PASSED - Server is ready!")
    print("   Next: Create shared contracts (Step 3)")
else:
    print(f"   {failed} check(s) failed - fix before proceeding")
print("=" * 60)