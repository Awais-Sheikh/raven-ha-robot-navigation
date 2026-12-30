"""
B1 - Direct VLM-Guided Navigation
Robot periodically captures an image, sends it to Gemini, and uses the response
to decide how to behave (normal speed vs. cautious/slow) near the pedestrian.
Logs data at the end: success, collision, min distance, path length, time,
plus VLM-specific metrics (number of calls, average latency).
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np
import google.generativeai as genai
from config import GEMINI_API_KEY
import time
import math
import io
import json

genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel('gemini-3.6-flash')

client = RemoteAPIClient()
sim = client.require('sim')

# ---- CONFIG ----
MAX_SPEED = 2.0
TURN_GAIN = 4.0
TRIAL_TIME_LIMIT = 90.0
GOAL_TOLERANCE = 0.35
COLLISION_DISTANCE = 0.3
VLM_CALL_INTERVAL = 5.0   # seconds between VLM calls (to avoid too many calls)
# -----------------------------------------------------------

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
{"pedestrian_visible": true or false, "risk_level": "low" or "medium" or "high", "recommended_action": "proceed" or "slow_down" or "stop"}
"""


def capture_image():
    img, resolution = sim.getVisionSensorImg(vision_sensor)
    img_array = np.frombuffer(img, dtype=np.uint8).reshape(resolution[1], resolution[0], 3)
    img_array = np.flip(img_array, axis=0)
    pil_image = Image.fromarray(img_array, 'RGB')
    return pil_image


def query_vlm(pil_image):
    """Send image to Gemini, return parsed JSON dict. Returns None on failure."""
    try:
        t0 = time.time()
        response = gemini_model.generate_content([VLM_PROMPT, pil_image])
        latency = time.time() - t0

        text = response.text.strip()
        # Remove markdown code fences if present
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        text = text.strip()

        parsed = json.loads(text)
        return parsed, latency
    except Exception as e:
        print(f"  [VLM call failed: {e}]")
        return None, None


print("Starting B1 (VLM-guided) trial...")
sim.startSimulation()
time.sleep(0.3)

start_time = time.time()
path_length = 0.0
min_distance = float('inf')
collision = False
success = False
vlm_calls = 0
vlm_latencies = []
fallback_count = 0

prev_pos = sim.getObjectPosition(robot_handle, -1)
bill_start = sim.getObjectPosition(bill_handle, -1)
bill_start_y = bill_start[1]
bill_end_y = bill_start_y + 2.0
bill_duration = TRIAL_TIME_LIMIT

last_vlm_call_time = -999
current_action = "proceed"  # default until first VLM response

while True:
    elapsed = time.time() - start_time
    if elapsed > TRIAL_TIME_LIMIT:
        print("Timeout reached.")
        break

    fraction = min(elapsed / bill_duration, 1.0)
    bill_y = bill_start_y + fraction * (bill_end_y - bill_start_y)
    sim.setObjectPosition(bill_handle, -1, [bill_start[0], bill_y, bill_start[2]])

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
        print(f"COLLISION at t={elapsed:.1f}s")
        break

    dist_to_goal = math.sqrt((robot_pos[0]-GOAL_X)**2 + (robot_pos[1]-GOAL_Y)**2)
    if dist_to_goal < GOAL_TOLERANCE:
        success = True
        print(f"GOAL REACHED at t={elapsed:.1f}s")
        break

    # --- Call VLM periodically ---
    if elapsed - last_vlm_call_time >= VLM_CALL_INTERVAL:
        last_vlm_call_time = elapsed
        img = capture_image()
        result, latency = query_vlm(img)
        vlm_calls += 1

        if result is not None:
            vlm_latencies.append(latency)
            pedestrian_seen = result.get("pedestrian_visible", False)
            raw_action = result.get("recommended_action", "proceed")
            # Only trust a cautious action if the VLM actually reports seeing a pedestrian.
            # This guards against inconsistent VLM outputs (e.g. risk=high with no pedestrian seen).
            if pedestrian_seen:
                current_action = raw_action
            else:
                current_action = "proceed"
            print(f"  [t={elapsed:.1f}s] VLM says: pedestrian={pedestrian_seen}, "
                  f"risk={result.get('risk_level')}, raw_action={raw_action}, used_action={current_action} (latency={latency:.2f}s)")
        else:
            fallback_count += 1
            current_action = "slow_down"  # safe fallback if VLM fails
            print(f"  [t={elapsed:.1f}s] VLM failed, using safe fallback (slow_down)")

    # --- Steering toward goal ---
    angle_to_goal = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
    heading_error = angle_to_goal - robot_heading
    heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

    # Speed depends on VLM's recommended action
    if current_action == "stop":
        base_speed = 0.0
    elif current_action == "slow_down":
        base_speed = MAX_SPEED * 0.3
    else:  # proceed
        base_speed = MAX_SPEED

    turn = TURN_GAIN * heading_error if base_speed > 0 else 0
    left_speed = base_speed - turn
    right_speed = base_speed + turn

    sim.setJointTargetVelocity(left_motor, left_speed)
    sim.setJointTargetVelocity(right_motor, right_speed)

    time.sleep(0.05)

sim.setJointTargetVelocity(left_motor, 0.0)
sim.setJointTargetVelocity(right_motor, 0.0)
sim.stopSimulation()

travel_time = time.time() - start_time
avg_latency = sum(vlm_latencies) / len(vlm_latencies) if vlm_latencies else 0

print("\n--- TRIAL RESULTS (B1) ---")
print(f"Success: {success}")
print(f"Collision: {collision}")
print(f"Min distance to Bill: {min_distance:.3f} m")
print(f"Path length: {path_length:.3f} m")
print(f"Travel time: {travel_time:.2f} s")
print(f"VLM calls made: {vlm_calls}")
print(f"VLM fallbacks (failed calls): {fallback_count}")
print(f"Average VLM latency: {avg_latency:.2f} s")
