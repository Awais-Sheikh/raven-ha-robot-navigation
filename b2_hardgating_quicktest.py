"""
B2 - Hard-Gating Baseline
VLM guidance is used ONLY if reliability exceeds a fixed threshold (set
BEFORE running, not tuned on results). Below threshold, navigation
reverts fully to conventional (B0-like) behaviour - VLM is ignored
completely, not partially trusted like in RAVEN-HA's continuous scaling.

This distinguishes "continuous reliability weighting" (RAVEN-HA) from
"binary accept/reject of unreliable guidance" (B2).

QUICK TEST: NUM_TRIALS=5 below for a cheap, fast sanity check before
committing to a full 30-trial campaign. Once you've reviewed this run,
change NUM_TRIALS to 30 and re-run for the real dataset.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np
from openai import OpenAI
from config import OPENROUTER_API_KEY, OPENROUTER_MODEL
import time
import math
import json
import re
import csv

# ============================================================
SCENARIO = "S6"       # change this each run: "S1", "S2", "S3", "S5", "S6"
NUM_TRIALS = 30          # QUICK TEST - change to 30 for the real campaign
RELIABILITY_THRESHOLD = 0.73   # fixed BEFORE running; not tuned on results
# ============================================================

MAX_SPEED = 2.0
TURN_GAIN = 4.0
TRIAL_TIME_LIMIT = 60.0
GOAL_TOLERANCE = 0.35
COLLISION_DISTANCE = 0.3
VLM_CALL_INTERVAL = 3.0

ai_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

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
Respond ONLY with a valid JSON object (no other text) in this exact format:
{"pedestrian_visible": true or false, "risk_level": "low" or "medium" or "high", "recommended_action": "proceed" or "slow_down" or "stop", "confidence": a number from 0.0 to 1.0}
"""

RISK_MAP = {"low": 0.0, "medium": 0.5, "high": 1.0}


def capture_image():
    img, resolution = sim.getVisionSensorImg(vision_sensor)
    img_array = np.frombuffer(img, dtype=np.uint8).reshape(resolution[1], resolution[0], 3)
    img_array = np.flip(img_array, axis=0)
    pil_image = Image.fromarray(img_array, 'RGB')
    import io, base64
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def query_vlm(image_b64):
    try:
        t0 = time.time()
        response = ai_client.chat.completions.create(
            model=OPENROUTER_MODEL,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": VLM_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}
            ]}],
            max_tokens=1200,
        )
        latency = time.time() - t0
        text = response.choices[0].message.content
        if text is None:
            print(f"    [VLM returned empty content]")
            return None, None
        text = text.strip()
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if not match:
            print(f"    [VLM call failed: no JSON found. RAW: {text[:300]!r}]")
            return None, None
        parsed = json.loads(match.group(0))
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


def decide_speed_factor_B2(result, previous_response):
    """
    Hard-gating: only use VLM guidance if reliability clears the fixed
    threshold. Below threshold, ignore the VLM entirely (full speed,
    conventional behaviour) rather than partially trusting it.
    """
    if result is None:
        return 0.3, 0.0, previous_response  # safe fallback (VLM unavailable, not a gating decision)

    pedestrian_seen = result.get("pedestrian_visible", False)
    reliability = compute_reliability(result, previous_response)

    if reliability >= RELIABILITY_THRESHOLD and pedestrian_seen:
        raw_action = result.get("recommended_action", "proceed")
        speed_factor = {"stop": 0.0, "slow_down": 0.3, "proceed": 1.0}.get(raw_action, 1.0)
    else:
        # Below threshold (or no pedestrian reported): VLM guidance rejected, conventional behaviour
        speed_factor = 1.0

    return speed_factor, reliability, result


def run_single_trial(robot_home_pos, robot_home_ori, bill_home_pos):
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
    gated_open_count = 0    # how many calls passed the threshold (VLM trusted)
    gated_closed_count = 0  # how many calls were below threshold (VLM rejected)

    prev_pos = sim.getObjectPosition(robot_handle, -1)
    last_vlm_call_time = -999
    current_speed_factor = 0.3  # cautious default until VLM weighs in at least once
    previous_response = None

    while True:
        elapsed = time.time() - start_time
        if elapsed > TRIAL_TIME_LIMIT:
            print("  Timeout reached.")
            break

        bill_target = get_pedestrian_trajectory(SCENARIO, bill_home_pos, elapsed, TRIAL_TIME_LIMIT)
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

        if elapsed - last_vlm_call_time >= VLM_CALL_INTERVAL:
            last_vlm_call_time = elapsed
            img_b64 = capture_image()
            result, latency = query_vlm(img_b64)
            vlm_calls += 1
            if result is not None:
                vlm_latencies.append(latency)
            else:
                fallback_count += 1

            current_speed_factor, reliability, previous_response = decide_speed_factor_B2(result, previous_response)
            if result is not None:
                reliability_scores.append(reliability)
                if reliability >= RELIABILITY_THRESHOLD:
                    gated_open_count += 1
                else:
                    gated_closed_count += 1

            status = result if result else "FAILED"
            gate = "OPEN(trust VLM)" if current_speed_factor != 1.0 or (result and reliability >= RELIABILITY_THRESHOLD and not result.get("pedestrian_visible")) else "CLOSED(ignore VLM)"
            print(f"    [t={elapsed:.1f}s] {status}, speed_factor={current_speed_factor:.2f}, gate={gate}")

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
        'condition': 'B2', 'scenario': SCENARIO, 'threshold': RELIABILITY_THRESHOLD,
        'success': success, 'collision': collision,
        'min_distance': round(min_distance, 3), 'path_length': round(path_length, 3),
        'travel_time': round(travel_time, 2), 'vlm_calls': vlm_calls,
        'vlm_fallbacks': fallback_count, 'avg_vlm_latency': round(avg_latency, 2),
        'avg_reliability': round(avg_reliability, 3),
        'gate_open_calls': gated_open_count, 'gate_closed_calls': gated_closed_count
    }


sim.startSimulation()
time.sleep(0.2)
robot_home_pos = sim.getObjectPosition(robot_handle, -1)
robot_home_ori = sim.getObjectOrientation(robot_handle, -1)
bill_home_pos = sim.getObjectPosition(bill_handle, -1)
sim.stopSimulation()
time.sleep(0.5)

csv_filename = f'results_b2_{SCENARIO}_quicktest.csv'
fieldnames = ['condition', 'scenario', 'threshold', 'success', 'collision', 'min_distance',
              'path_length', 'travel_time', 'vlm_calls', 'vlm_fallbacks', 'avg_vlm_latency',
              'avg_reliability', 'gate_open_calls', 'gate_closed_calls']

with open(csv_filename, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for trial_num in range(1, NUM_TRIALS + 1):
        print(f"\n========== B2 (threshold={RELIABILITY_THRESHOLD}) / {SCENARIO} - TRIAL {trial_num} of {NUM_TRIALS} ==========")
        result = run_single_trial(robot_home_pos, robot_home_ori, bill_home_pos)
        print(f"  Success={result['success']}, Collision={result['collision']}, "
              f"MinDist={result['min_distance']}m, Time={result['travel_time']}s, "
              f"GateOpen={result['gate_open_calls']}, GateClosed={result['gate_closed_calls']}")
        writer.writerow(result)
        f.flush()

print(f"\n\nDone! Results saved to {csv_filename}")
