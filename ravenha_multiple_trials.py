"""
RAVEN-HA - Reliability-Aware VLM-Guided Navigation
Extends B1 by adding:
1. Temporal consistency check between consecutive VLM responses
2. A reliability score based on consistency + validity of the response
3. Reliability-weighted robot speed (not just binary proceed/slow/stop)

Bill's movement comes from scenarios.py (shared across B0/B1/RAVEN-HA) so all
three conditions see identical pedestrian behaviour for a given scenario.
Set SCENARIO inside scenarios.py before running a batch of trials.

OPENROUTER: VLM calls go through OpenRouter (openrouter.ai) using
google/gemini-3.6-flash -- same checkpoint as before, different billing
gateway (avoids the free-tier daily-quota and Google Cloud Billing issues).

CONTROL-LOOP BUG FIX (this version): previously, the VLM call BLOCKED the
main control loop -- while waiting several seconds for a response, the
robot kept executing its last-set motor speeds with NO heading correction,
which could cause it to spin out of control and rack up hundreds of
metres of path length before timing out. VLM calls now run in a
background thread (VLMWorker); the main loop keeps recomputing heading
correction and setting motor speeds every 0.05s regardless of whether a
VLM call is in flight, and simply picks up the result (updating the
reliability-weighted speed factor) once it's ready.

Also includes one automatic retry on HTTP 429 (rate-limited) before
counting the call as a fallback.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np
import requests
import base64
import io
import threading
from config import OPENROUTER_API_KEY, OPENROUTER_MODEL
import time
import math
import json
import csv
from scenarios import get_pedestrian_position, SCENARIO

client = RemoteAPIClient()
sim = client.require('sim')

# ---- CONFIG ----
MAX_SPEED = 2.0
TURN_GAIN = 4.0
TRIAL_TIME_LIMIT = 90.0
GOAL_TOLERANCE = 0.35
COLLISION_DISTANCE = 0.3
VLM_CALL_INTERVAL = 5.0
NUM_TRIALS = 30
REQUEST_TIMEOUT_S = 20.0
CONTROL_TICK_S = 0.05
# -----------------------------------------------------------

robot_handle = sim.getObject('/PioneerP3DX')
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle = sim.getObject('/Bill')
goal_handle = sim.getObject('/goal')
vision_sensor = sim.getObject('/PioneerP3DX/visionSensor')

goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]
print(f"Running scenario: {SCENARIO}")
print(f"Using model via OpenRouter: {OPENROUTER_MODEL}")

VLM_PROMPT = """You are a safety perception module for a mobile robot. Look at this image from the robot's camera.
Respond ONLY with a valid JSON object (no other text) in this exact format:
{"pedestrian_visible": true or false, "risk_level": "low" or "medium" or "high", "recommended_action": "proceed" or "slow_down" or "stop", "confidence": a number from 0.0 to 1.0}
"""

RISK_MAP = {"low": 0.0, "medium": 0.5, "high": 1.0}
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def capture_image():
    img, resolution = sim.getVisionSensorImg(vision_sensor)
    img_array = np.frombuffer(img, dtype=np.uint8).reshape(resolution[1], resolution[0], 3)
    img_array = np.flip(img_array, axis=0)
    return Image.fromarray(img_array, 'RGB')


def image_to_base64(pil_image):
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _call_openrouter_once(b64_img):
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
                ]
            }
        ],
        "reasoning": {"effort": "low"},
        "provider": {"sort": "throughput"}  # prefer the fastest/least-congested route
    }
    response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT_S)
    response.raise_for_status()
    data = response.json()
    text = data["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()
    return json.loads(text)


def query_vlm(pil_image):
    """Runs inside the background worker thread -- fine to block here."""
    t0 = time.time()
    b64_img = image_to_base64(pil_image)
    max_attempts = 3  # 1 initial + 2 retries on rate-limit
    for attempt in range(max_attempts):
        try:
            parsed = _call_openrouter_once(b64_img)
            required_keys = {"pedestrian_visible", "risk_level", "recommended_action"}
            if not required_keys.issubset(parsed.keys()) or parsed.get("risk_level") not in RISK_MAP:
                return None, time.time() - t0
            return parsed, time.time() - t0
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 429 and attempt < max_attempts - 1:
                wait_s = 2.0 * (attempt + 1)
                print(f"    [Rate-limited (429), retry {attempt+1}/{max_attempts-1} after {wait_s:.0f}s...]")
                time.sleep(wait_s)
                continue
            print(f"    [VLM call failed: {e}]")
            return None, time.time() - t0
        except Exception as e:
            print(f"    [VLM call failed: {e}]")
            return None, time.time() - t0
    return None, time.time() - t0


def compute_reliability(current, previous):
    confidence = current.get("confidence", 0.5)
    try:
        confidence = float(confidence)
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.5

    if previous is None:
        temporal_consistency = 0.5
    else:
        same_visibility = (current.get("pedestrian_visible") == previous.get("pedestrian_visible"))
        risk_diff = abs(RISK_MAP.get(current.get("risk_level"), 0.5) -
                         RISK_MAP.get(previous.get("risk_level"), 0.5))
        risk_consistency = 1.0 - risk_diff
        temporal_consistency = (0.5 * same_visibility) + (0.5 * risk_consistency)

    reliability = 0.5 * confidence + 0.5 * temporal_consistency
    return round(reliability, 3)


class VLMWorker:
    """
    Runs query_vlm() in a background thread so the main control loop is
    NEVER blocked on the network. call start(img) to kick off a request;
    the main loop polls collect() each tick to pick up a finished result
    exactly once.
    """
    def __init__(self):
        self.thread = None
        self._result = None
        self._latency = None
        self._finished = False
        self._collected = True

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, pil_image):
        self._finished = False
        self._collected = False
        self._result = None
        self._latency = None
        self.thread = threading.Thread(target=self._run, args=(pil_image,), daemon=True)
        self.thread.start()

    def _run(self, pil_image):
        result, latency = query_vlm(pil_image)
        self._result = result
        self._latency = latency
        self._finished = True

    def collect(self):
        if self._finished and not self._collected:
            self._collected = True
            return self._result, self._latency
        return None


# Record home positions
sim.startSimulation()
time.sleep(0.2)
robot_home_pos = sim.getObjectPosition(robot_handle, -1)
robot_home_ori = sim.getObjectOrientation(robot_handle, -1)
bill_home_pos = sim.getObjectPosition(bill_handle, -1)
sim.stopSimulation()
time.sleep(0.5)

results = []

for trial_num in range(1, NUM_TRIALS + 1):
    print(f"\n========== RAVEN-HA TRIAL {trial_num} of {NUM_TRIALS} ==========")

    sim.startSimulation()
    time.sleep(0.2)
    sim.setObjectPosition(robot_handle, -1, robot_home_pos)
    sim.setObjectOrientation(robot_handle, -1, robot_home_ori)
    sim.setObjectPosition(bill_handle, -1, bill_home_pos)
    time.sleep(0.2)

    start_time = time.time()
    path_length = 0.0
    min_distance = float('inf')
    collision = False
    success = False
    vlm_calls = 0
    vlm_latencies = []
    fallback_count = 0
    reliability_scores = []

    prev_pos = sim.getObjectPosition(robot_handle, -1)

    last_vlm_call_time = -999
    current_speed_factor = 0.3  # start cautious until the VLM weighs in at least once
    previous_response = None
    worker = VLMWorker()

    while True:
        elapsed = time.time() - start_time
        if elapsed > TRIAL_TIME_LIMIT:
            print("  Timeout reached.")
            break

        bill_new_pos = get_pedestrian_position(SCENARIO, elapsed, bill_home_pos, TRIAL_TIME_LIMIT)
        sim.setObjectPosition(bill_handle, -1, bill_new_pos)

        robot_pos = sim.getObjectPosition(robot_handle, -1)
        robot_ori = sim.getObjectOrientation(robot_handle, -1)
        robot_heading = robot_ori[2]
        bill_pos = sim.getObjectPosition(bill_handle, -1)

        dx = robot_pos[0] - prev_pos[0]
        dy = robot_pos[1] - prev_pos[1]
        path_length += math.sqrt(dx*dx + dy*dy)
        prev_pos = robot_pos

        dist_to_bill = math.sqrt((robot_pos[0]-bill_pos[0])**2 + (robot_pos[1]-bill_pos[1])**2)
        min_distance = min(min_distance, dist_to_bill)

        if dist_to_bill < COLLISION_DISTANCE:
            collision = True
            print(f"  COLLISION at t={elapsed:.1f}s")
            break

        dist_to_goal = math.sqrt((robot_pos[0]-GOAL_X)**2 + (robot_pos[1]-GOAL_Y)**2)
        if dist_to_goal < GOAL_TOLERANCE:
            success = True
            print(f"  GOAL REACHED at t={elapsed:.1f}s")
            break

        # --- Non-blocking VLM handling ---
        if (not worker.busy()) and (elapsed - last_vlm_call_time >= VLM_CALL_INTERVAL):
            last_vlm_call_time = elapsed
            img = capture_image()
            worker.start(img)

        collected = worker.collect()
        if collected is not None:
            result, latency = collected
            vlm_calls += 1
            if result is not None:
                vlm_latencies.append(latency)
                reliability = compute_reliability(result, previous_response)
                reliability_scores.append(reliability)
                previous_response = result

                pedestrian_seen = result.get("pedestrian_visible", False)
                risk = result.get("risk_level", "low")
                risk_value = RISK_MAP.get(risk, 0.0)

                if pedestrian_seen:
                    caution = risk_value * reliability
                    current_speed_factor = max(0.0, 1.0 - caution)
                else:
                    current_speed_factor = 1.0

                print(f"    [t={elapsed:.1f}s] pedestrian={pedestrian_seen}, risk={risk}, "
                      f"reliability={reliability}, speed_factor={current_speed_factor:.2f} (latency={latency:.2f}s)")
            else:
                fallback_count += 1
                current_speed_factor = 0.3
                previous_response = None
                print(f"    [t={elapsed:.1f}s] VLM call failed -> fallback (speed_factor=0.3)")

        # --- Heading correction runs EVERY tick (0.05s), VLM call or not ---
        angle_to_goal = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
        heading_error = angle_to_goal - robot_heading
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        base_speed = MAX_SPEED * current_speed_factor
        turn = TURN_GAIN * heading_error if base_speed > 0 else 0
        left_speed = base_speed - turn
        right_speed = base_speed + turn

        sim.setJointTargetVelocity(left_motor, left_speed)
        sim.setJointTargetVelocity(right_motor, right_speed)

        time.sleep(CONTROL_TICK_S)

    sim.setJointTargetVelocity(left_motor, 0.0)
    sim.setJointTargetVelocity(right_motor, 0.0)
    sim.stopSimulation()
    time.sleep(0.5)

    travel_time = time.time() - start_time
    avg_latency = sum(vlm_latencies) / len(vlm_latencies) if vlm_latencies else 0
    avg_reliability = sum(reliability_scores) / len(reliability_scores) if reliability_scores else 0

    print(f"  Success={success}, Collision={collision}, MinDist={min_distance:.3f}m, "
          f"PathLen={path_length:.3f}m, Time={travel_time:.2f}s, VLMcalls={vlm_calls}, "
          f"AvgReliability={avg_reliability:.3f}")

    results.append({
        'trial': trial_num,
        'condition': 'RAVEN-HA',
        'scenario': SCENARIO,
        'success': success,
        'collision': collision,
        'min_distance': round(min_distance, 3),
        'path_length': round(path_length, 3),
        'travel_time': round(travel_time, 2),
        'vlm_calls': vlm_calls,
        'vlm_fallbacks': fallback_count,
        'avg_vlm_latency': round(avg_latency, 2),
        'avg_reliability': round(avg_reliability, 3)
    })

csv_filename = f'results_ravenha_{SCENARIO}.csv'
with open(csv_filename, 'w', newline='') as f:
    fieldnames = ['trial', 'condition', 'scenario', 'success', 'collision', 'min_distance',
                  'path_length', 'travel_time', 'vlm_calls', 'vlm_fallbacks',
                  'avg_vlm_latency', 'avg_reliability']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print(f"\n\nAll {NUM_TRIALS} RAVEN-HA trials complete! Results saved to {csv_filename}")
print("\n--- SUMMARY ---")
success_count = sum(1 for r in results if r['success'])
collision_count = sum(1 for r in results if r['collision'])
print(f"Success rate: {success_count}/{NUM_TRIALS}")
print(f"Collision rate: {collision_count}/{NUM_TRIALS}")
