"""
B1 - VLM-Guided Navigation, S4 (multiple pedestrians)

Same as b1_multiple_trials.py (non-blocking VLM worker thread, OpenRouter
Gemini 3.6 Flash, one retry on HTTP 429) but extended to track TWO
pedestrians (Bill, Bill2) via scenarios.py's get_pedestrian_position_multi().

WHAT DID NOT CHANGE: the VLM prompt still asks about "a pedestrian"
(singular, pedestrian_visible: true/false) rather than explicitly asking
the model to reason about two separate people. This matches the paper's
existing VLM output schema (ht/mt/pt/qt describe ONE contextual
interpretation per call, Section 2.3) rather than inventing a new
multi-human schema for S4 alone. The VLM's single yes/no + risk/action
reading is used the same way B1 uses it for every other scenario;
distance-based safety (which pedestrian is nearer, collision check) is
still handled deterministically outside the VLM, same as always.

NOTE FOR YOUR PAPER (limitations / Section 6): because the VLM prompt
doesn't distinguish "one pedestrian visible" from "two pedestrians
visible", B1 and RAVEN-HA's VLM-derived caution in S4 is not sensitive
to WHICH or HOW MANY pedestrians are near the robot -- only to whether
at least one is visible and how risky the model judges the scene. If you
want the VLM to reason explicitly about pedestrian count for S4, the
prompt and JSON schema would need a documented change before collecting
data (and that change would need to apply consistently to B1 and
RAVEN-HA, and be noted as a scenario-specific protocol variation).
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
from scenarios import get_pedestrian_position_multi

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
SCENARIO = "S4"
# -----------------------------------------------------------

robot_handle = sim.getObject('/PioneerP3DX')
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle = sim.getObject('/Bill')
bill2_handle = sim.getObject('/Bill2')
goal_handle = sim.getObject('/goal')
vision_sensor = sim.getObject('/PioneerP3DX/visionSensor')

goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]
print(f"Running scenario: {SCENARIO} (B1, 2 pedestrians)")
print(f"Using model via OpenRouter: {OPENROUTER_MODEL}")

VLM_PROMPT = """You are a safety perception module for a mobile robot. Look at this image from the robot's camera.
Respond ONLY with a valid JSON object (no other text) in this exact format:
{"pedestrian_visible": true or false, "risk_level": "low" or "medium" or "high", "recommended_action": "proceed" or "slow_down" or "stop"}
"""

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
        "provider": {"sort": "throughput"}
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
    t0 = time.time()
    b64_img = image_to_base64(pil_image)
    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            parsed = _call_openrouter_once(b64_img)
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


class VLMWorker:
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


# Record home positions for BOTH pedestrians once, before the trial loop
sim.startSimulation()
time.sleep(0.2)
robot_home_pos = sim.getObjectPosition(robot_handle, -1)
robot_home_ori = sim.getObjectOrientation(robot_handle, -1)
bill_home_pos = sim.getObjectPosition(bill_handle, -1)
bill2_home_pos = sim.getObjectPosition(bill2_handle, -1)
sim.stopSimulation()
time.sleep(0.5)

home_positions = {"Bill": bill_home_pos, "Bill2": bill2_home_pos}

results = []

for trial_num in range(1, NUM_TRIALS + 1):
    print(f"\n========== B1 TRIAL {trial_num} of {NUM_TRIALS} (S4) ==========")

    sim.startSimulation()
    time.sleep(0.2)
    sim.setObjectPosition(robot_handle, -1, robot_home_pos)
    sim.setObjectOrientation(robot_handle, -1, robot_home_ori)
    sim.setObjectPosition(bill_handle, -1, bill_home_pos)
    sim.setObjectPosition(bill2_handle, -1, bill2_home_pos)
    time.sleep(0.2)

    start_time = time.time()
    path_length = 0.0
    min_distance = float('inf')
    collision = False
    success = False
    vlm_calls = 0
    vlm_latencies = []
    fallback_count = 0

    prev_pos = sim.getObjectPosition(robot_handle, -1)

    last_vlm_call_time = -999
    current_action = "slow_down"
    worker = VLMWorker()

    while True:
        elapsed = time.time() - start_time
        if elapsed > TRIAL_TIME_LIMIT:
            print("  Timeout reached.")
            break

        ped_positions = get_pedestrian_position_multi(elapsed, home_positions, TRIAL_TIME_LIMIT)
        sim.setObjectPosition(bill_handle, -1, ped_positions["Bill"])
        sim.setObjectPosition(bill2_handle, -1, ped_positions["Bill2"])

        robot_pos = sim.getObjectPosition(robot_handle, -1)
        robot_ori = sim.getObjectOrientation(robot_handle, -1)
        robot_heading = robot_ori[2]

        dx = robot_pos[0] - prev_pos[0]
        dy = robot_pos[1] - prev_pos[1]
        path_length += math.sqrt(dx*dx + dy*dy)
        prev_pos = robot_pos

        dist_bill = math.sqrt(
            (robot_pos[0]-ped_positions["Bill"][0])**2 + (robot_pos[1]-ped_positions["Bill"][1])**2
        )
        dist_bill2 = math.sqrt(
            (robot_pos[0]-ped_positions["Bill2"][0])**2 + (robot_pos[1]-ped_positions["Bill2"][1])**2
        )
        dist_to_nearest = min(dist_bill, dist_bill2)
        min_distance = min(min_distance, dist_to_nearest)

        if dist_to_nearest < COLLISION_DISTANCE:
            collision = True
            closest_name = "Bill" if dist_bill < dist_bill2 else "Bill2"
            print(f"  COLLISION with {closest_name} at t={elapsed:.1f}s")
            break

        dist_to_goal = math.sqrt((robot_pos[0]-GOAL_X)**2 + (robot_pos[1]-GOAL_Y)**2)
        if dist_to_goal < GOAL_TOLERANCE:
            success = True
            print(f"  GOAL REACHED at t={elapsed:.1f}s")
            break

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
                pedestrian_seen = result.get("pedestrian_visible", False)
                raw_action = result.get("recommended_action", "proceed")
                current_action = raw_action if pedestrian_seen else "proceed"
                print(f"    [t={elapsed:.1f}s] pedestrian={pedestrian_seen}, risk={result.get('risk_level')}, "
                      f"action={current_action} (latency={latency:.2f}s)")
            else:
                fallback_count += 1
                current_action = "slow_down"
                print(f"    [t={elapsed:.1f}s] VLM call failed -> fallback (slow_down)")

        angle_to_goal = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
        heading_error = angle_to_goal - robot_heading
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        if current_action == "stop":
            base_speed = 0.0
        elif current_action == "slow_down":
            base_speed = MAX_SPEED * 0.3
        else:
            base_speed = MAX_SPEED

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

    print(f"  Success={success}, Collision={collision}, MinDist={min_distance:.3f}m, "
          f"PathLen={path_length:.3f}m, Time={travel_time:.2f}s, VLMcalls={vlm_calls}")

    results.append({
        'trial': trial_num,
        'condition': 'B1',
        'scenario': SCENARIO,
        'success': success,
        'collision': collision,
        'min_distance': round(min_distance, 3),
        'path_length': round(path_length, 3),
        'travel_time': round(travel_time, 2),
        'vlm_calls': vlm_calls,
        'vlm_fallbacks': fallback_count,
        'avg_vlm_latency': round(avg_latency, 2)
    })

csv_filename = f'results_b1_{SCENARIO}.csv'
with open(csv_filename, 'w', newline='') as f:
    fieldnames = ['trial', 'condition', 'scenario', 'success', 'collision', 'min_distance',
                  'path_length', 'travel_time', 'vlm_calls', 'vlm_fallbacks', 'avg_vlm_latency']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print(f"\n\nAll {NUM_TRIALS} B1 trials complete! Results saved to {csv_filename}")
print("\n--- SUMMARY ---")
success_count = sum(1 for r in results if r['success'])
collision_count = sum(1 for r in results if r['collision'])
print(f"Success rate: {success_count}/{NUM_TRIALS}")
print(f"Collision rate: {collision_count}/{NUM_TRIALS}")
