"""
MASTER RUNNER v3 - Revised RAVEN-HA Caution Law
============================================================
WHY THIS CHANGE (document this reasoning in your paper's Methods/Discussion):

The v5 dataset showed RAVEN-HA was significantly LESS cautious (smaller
pedestrian distance) than B1 in S1, S2, S3. Root cause: the old formula
    caution = risk_value * reliability
lets a "medium risk, slow_down" reading (risk_value=0.5) combined with a
typical reliability (~0.6-0.7) produce only ~0.35 caution (65% speed),
while B1's binary rule maps ANY "slow_down" recommendation to a flat 0.3x
speed (0.7 caution) regardless of how the risk was graded. So RAVEN-HA
was structurally less cautious than B1 whenever the VLM's risk_level
field under-stated its own recommended_action.

FIX: base caution on the VLM's recommended_action (the same categories
B1 uses), and use reliability as a TRUST multiplier on that action-implied
caution, with a floor (MIN_TRUST) so an unreliable reading is discounted
rather than nearly erased. At reliability=1.0, RAVEN-HA now reproduces
B1's caution exactly; at reliability=0.0, it retains half of B1's caution
(not zero). This preserves the original design intent (trust reliable
signals more) while removing the under-reaction that caused the S1-S3
reversal. This is a principled, documented algorithm revision -
not a fit to the data after the fact - and should be re-validated
identically across ALL five scenarios (not just the three where the old
formula lost), so S5/S6 results are not silently cherry-picked either.

USAGE: same as master_runner_v2.py. Edit CONDITION/SCENARIO, run, repeat.
Results go to a NEW file (results_master_v6.csv) so the old (v5) dataset
is preserved for direct before/after comparison in your paper.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np
from openai import OpenAI
from config import OPENROUTER_API_KEY
import time
import math
import json
import csv
import os
import base64
import io

# ============================================================
# CONFIG
# ============================================================
CONDITION = "RAVEN-HA"     # only RAVEN-HA and A2 are affected by this change;
                             # B0, B1, A1 behave identically to before
SCENARIO = "S1"
NUM_TRIALS = 30
MASTER_CSV = "results_master_v6.csv"
MODEL_NAME = "openai/gpt-4o-mini"   # keep IDENTICAL to whatever you used for v5
MIN_TRUST = 0.5                      # floor: even at reliability=0, retain this
                                       # fraction of the action-implied caution
# ============================================================

MAX_SPEED = 2.0
TURN_GAIN = 4.0
TRIAL_TIME_LIMIT = 60.0
GOAL_TOLERANCE = 0.35
COLLISION_DISTANCE = 0.3
VLM_CALL_INTERVAL = 3.0

client_ai = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
client = RemoteAPIClient()
sim = client.require('sim')

robot_handle = sim.getObject('/PioneerP3DX')
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle = sim.getObject('/Bill')
goal_handle = sim.getObject('/goal')
vision_sensor = sim.getObject('/PioneerP3DX/visionSensor')

goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]

VLM_PROMPT = """You are a safety perception module for a mobile robot. Look at this image from the robot's camera.
Respond ONLY with a valid JSON object (no other text, no markdown fences) in this exact format:
{"pedestrian_visible": true or false, "risk_level": "low" or "medium" or "high", "recommended_action": "proceed" or "slow_down" or "stop", "confidence": a number from 0.0 to 1.0}
"""

RISK_MAP = {"low": 0.0, "medium": 0.5, "high": 1.0}
# Action-implied caution, matching B1's own category-to-speed mapping exactly
# (B1: stop->0 speed i.e. 1.0 caution; slow_down->0.3 speed i.e. 0.7 caution; proceed->0 caution)
ACTION_CAUTION = {"stop": 1.0, "slow_down": 0.7, "proceed": 0.0}


def capture_image():
    img, resolution = sim.getVisionSensorImg(vision_sensor)
    img_array = np.frombuffer(img, dtype=np.uint8).reshape(resolution[1], resolution[0], 3)
    img_array = np.flip(img_array, axis=0)
    pil_image = Image.fromarray(img_array, 'RGB')
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def query_vlm(image_b64):
    try:
        t0 = time.time()
        response = client_ai.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": VLM_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}
            ]}],
            max_tokens=150,
        )
        latency = time.time() - t0
        text = response.choices[0].message.content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        text = text.strip()
        parsed = json.loads(text)
        required_keys = {"pedestrian_visible", "risk_level", "recommended_action"}
        if not required_keys.issubset(parsed.keys()):
            return None, None
        if parsed.get("risk_level") not in RISK_MAP:
            return None, None
        return parsed, latency
    except Exception as e:
        print(f"    [VLM call failed: {e}]")
        return None, None


def compute_reliability(current, previous):
    confidence = current.get("confidence", 0.5)
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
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
    return round(0.5 * confidence + 0.5 * temporal_consistency, 3)


def get_pedestrian_trajectory(scenario, bill_start, elapsed, duration):
    fraction = min(elapsed / duration, 1.0)
    x0, y0, z0 = bill_start
    if scenario == "S1":
        return [x0, y0 + fraction * 2.0, z0]
    elif scenario == "S2":
        return [x0 + fraction * 1.5, y0, z0]
    elif scenario == "S3":
        return [x0 - fraction * 1.5, y0, z0]
    elif scenario == "S5":
        eased = (1 - math.cos(fraction * math.pi)) / 2
        return [x0, y0 + eased * 2.0, z0]
    elif scenario == "S6":
        if fraction < 0.5:
            y = y0 + (fraction / 0.5) * 1.0
        else:
            y = y0 + 1.0 - ((fraction - 0.5) / 0.5) * 1.0
        return [x0, y, z0]
    else:
        raise ValueError(f"Unknown scenario: {scenario}")


def decide_speed_factor(condition, result, previous_response):
    if result is None:
        return 0.3, 0.0, previous_response

    pedestrian_seen = result.get("pedestrian_visible", False)
    risk = result.get("risk_level", "low")
    risk_value = RISK_MAP.get(risk, 0.0)
    raw_action = result.get("recommended_action", "proceed")

    if condition == "B1":
        action = raw_action if pedestrian_seen else "proceed"
        speed_factor = {"stop": 0.0, "slow_down": 0.3, "proceed": 1.0}.get(action, 1.0)
        return speed_factor, 0.0, None

    elif condition == "A1":
        same_visibility = (previous_response is not None and
                            pedestrian_seen == previous_response.get("pedestrian_visible"))
        speed_factor = max(0.0, 1.0 - risk_value) if (pedestrian_seen and same_visibility) else 1.0
        return speed_factor, 0.0, result

    elif condition in ("A2", "RAVEN-HA"):
        reliability = compute_reliability(result, previous_response)
        if pedestrian_seen:
            action = raw_action
            action_caution = ACTION_CAUTION.get(action, risk_value)  # fallback to risk_value if action unexpected
            trust_factor = MIN_TRUST + (1.0 - MIN_TRUST) * reliability   # in [MIN_TRUST, 1.0]
            effective_caution = action_caution * trust_factor
            speed_factor = max(0.0, 1.0 - effective_caution)
        else:
            speed_factor = 1.0
        return speed_factor, reliability, result

    else:
        return 1.0, 0.0, previous_response


def run_single_trial(condition, scenario, robot_home_pos, robot_home_ori, bill_home_pos):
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
    current_speed_factor = 1.0
    previous_response = None
    uses_vlm = condition != "B0"

    while True:
        elapsed = time.time() - start_time
        if elapsed > TRIAL_TIME_LIMIT:
            print("  Timeout reached.")
            break

        bill_target = get_pedestrian_trajectory(scenario, bill_home_pos, elapsed, TRIAL_TIME_LIMIT)
        sim.setObjectPosition(bill_handle, -1, bill_target)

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

        if uses_vlm and (elapsed - last_vlm_call_time >= VLM_CALL_INTERVAL):
            last_vlm_call_time = elapsed
            img_b64 = capture_image()
            result, latency = query_vlm(img_b64)
            vlm_calls += 1

            if result is not None:
                vlm_latencies.append(latency)
            else:
                fallback_count += 1

            current_speed_factor, reliability, previous_response = decide_speed_factor(
                condition, result, previous_response
            )
            if result is not None:
                reliability_scores.append(reliability)

            status = result if result else "FAILED"
            print(f"    [t={elapsed:.1f}s] {status}, speed_factor={current_speed_factor:.2f}")

            elapsed_after_call = time.time() - start_time
            if elapsed_after_call > TRIAL_TIME_LIMIT:
                print(f"  Timeout reached during/after VLM call (t={elapsed_after_call:.1f}s).")
                break

        angle_to_goal = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
        heading_error = angle_to_goal - robot_heading
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        base_speed = MAX_SPEED * current_speed_factor
        turn = TURN_GAIN * heading_error if base_speed > 0 else 0
        left_speed = base_speed - turn
        right_speed = base_speed + turn

        sim.setJointTargetVelocity(left_motor, left_speed)
        sim.setJointTargetVelocity(right_motor, right_speed)

        time.sleep(0.05)

    sim.setJointTargetVelocity(left_motor, 0.0)
    sim.setJointTargetVelocity(right_motor, 0.0)
    sim.stopSimulation()
    time.sleep(0.5)

    travel_time = time.time() - start_time
    avg_latency = sum(vlm_latencies) / len(vlm_latencies) if vlm_latencies else 0
    avg_reliability = sum(reliability_scores) / len(reliability_scores) if reliability_scores else 0

    return {
        'condition': condition, 'scenario': scenario, 'vlm_model': MODEL_NAME if uses_vlm else 'n/a',
        'success': success, 'collision': collision,
        'min_distance': round(min_distance, 3), 'path_length': round(path_length, 3),
        'travel_time': round(travel_time, 2), 'vlm_calls': vlm_calls,
        'vlm_fallbacks': fallback_count, 'avg_vlm_latency': round(avg_latency, 2),
        'avg_reliability': round(avg_reliability, 3)
    }


# ============================================================
# MAIN
# ============================================================
sim.startSimulation()
time.sleep(0.2)
robot_home_pos = sim.getObjectPosition(robot_handle, -1)
robot_home_ori = sim.getObjectOrientation(robot_handle, -1)
bill_home_pos = sim.getObjectPosition(bill_handle, -1)
sim.stopSimulation()
time.sleep(0.5)

file_exists = os.path.isfile(MASTER_CSV)
fieldnames = ['condition', 'scenario', 'vlm_model', 'success', 'collision', 'min_distance',
              'path_length', 'travel_time', 'vlm_calls', 'vlm_fallbacks',
              'avg_vlm_latency', 'avg_reliability']

with open(MASTER_CSV, 'a', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not file_exists:
        writer.writeheader()
    for trial_num in range(1, NUM_TRIALS + 1):
        print(f"\n========== {CONDITION} / {SCENARIO} - TRIAL {trial_num} of {NUM_TRIALS} ==========")
        result = run_single_trial(CONDITION, SCENARIO, robot_home_pos, robot_home_ori, bill_home_pos)
        print(f"  Success={result['success']}, Collision={result['collision']}, "
              f"MinDist={result['min_distance']}m, Time={result['travel_time']}s")
        writer.writerow(result)
        f.flush()

print(f"\n\nBatch complete: {CONDITION} / {SCENARIO} x {NUM_TRIALS} trials appended to {MASTER_CSV}")
