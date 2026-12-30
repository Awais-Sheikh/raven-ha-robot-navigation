"""
B0 - Baseline Navigation, S4 (multiple pedestrians)

Adapted from b0_baseline_trial.py: same simple distance-threshold safety
rule (no VLM) -- robot slows down if EITHER pedestrian is closer than
SAFE_DISTANCE, no other reasoning. Extended to:
  - track TWO pedestrians (Bill, Bill2) at once
  - run NUM_TRIALS=30 trials in a batch and log to CSV, matching the
    b1_multiple_trials.py / ravenha_multiple_trials.py pattern used for
    S1/S2/S3/S5/S6, so results_b0_S4.csv has the same columns as your
    other results_b0_*.csv files and can be analysed the same way.

CHANGES FROM b0_baseline_trial.py (note these in your paper's methods,
same as the other infrastructure-fix notes already in the paper):
  - TRIAL_TIME_LIMIT: 30.0s -> 90.0s, GOAL_TOLERANCE: 0.2m -> 0.35m, to
    match the config already used by b1_multiple_trials.py and
    ravenha_multiple_trials.py. b0_baseline_trial.py used different
    values than the B1/RAVEN-HA scripts; running S4's B0 at 30s would
    have given B0 three times less time to reach the goal than B1/
    RAVEN-HA get for the exact same scenario, which is not a fair
    same-conditions comparison. (Worth double-checking whether your
    S1/S2/S3/S5/S6 B0 runs used 30s too -- if so the same fix may need
    to be applied retroactively and re-run for a valid B0 comparison
    there as well.)
  - Movement now comes from scenarios.py's get_pedestrian_position_multi()
    instead of inline per-script movement code, so Bill/Bill2's motion is
    defined in exactly one place and is guaranteed identical to what
    B1 and RAVEN-HA see in b1_S4_multiple_trials.py /
    ravenha_S4_multiple_trials.py.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import time
import math
import csv
from scenarios import get_pedestrian_position_multi

client = RemoteAPIClient()
sim = client.require('sim')

# ---- CONFIG (matched to b1/ravenha S4 scripts for a fair comparison) ----
SAFE_DISTANCE = 0.6
MAX_SPEED = 2.0
TURN_GAIN = 4.0
TRIAL_TIME_LIMIT = 90.0
GOAL_TOLERANCE = 0.35
COLLISION_DISTANCE = 0.3
NUM_TRIALS = 30
SCENARIO = "S4"
# ---------------------------------------------------------------------

robot_handle = sim.getObject('/PioneerP3DX')
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle = sim.getObject('/Bill')
bill2_handle = sim.getObject('/Bill2')
goal_handle = sim.getObject('/goal')

goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]
print(f"Running scenario: {SCENARIO} (B0 baseline, 2 pedestrians)")

# Record home positions once, before the trial loop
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
    print(f"\n========== B0 TRIAL {trial_num} of {NUM_TRIALS} (S4) ==========")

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

    prev_pos = sim.getObjectPosition(robot_handle, -1)

    while True:
        elapsed = time.time() - start_time
        if elapsed > TRIAL_TIME_LIMIT:
            print("  Timeout reached.")
            break

        # --- Move both pedestrians from the single shared trajectory source ---
        ped_positions = get_pedestrian_position_multi(elapsed, home_positions, TRIAL_TIME_LIMIT)
        sim.setObjectPosition(bill_handle, -1, ped_positions["Bill"])
        sim.setObjectPosition(bill2_handle, -1, ped_positions["Bill2"])

        robot_pos = sim.getObjectPosition(robot_handle, -1)
        robot_ori = sim.getObjectOrientation(robot_handle, -1)
        robot_heading = robot_ori[2]

        # --- Track path length ---
        dx = robot_pos[0] - prev_pos[0]
        dy = robot_pos[1] - prev_pos[1]
        path_length += math.sqrt(dx*dx + dy*dy)
        prev_pos = robot_pos

        # --- Distance to BOTH pedestrians; take the closer one ---
        dist_bill = math.sqrt(
            (robot_pos[0]-ped_positions["Bill"][0])**2 + (robot_pos[1]-ped_positions["Bill"][1])**2
        )
        dist_bill2 = math.sqrt(
            (robot_pos[0]-ped_positions["Bill2"][0])**2 + (robot_pos[1]-ped_positions["Bill2"][1])**2
        )
        dist_to_nearest = min(dist_bill, dist_bill2)
        min_distance = min(min_distance, dist_to_nearest)

        # --- Collision check against EITHER pedestrian ---
        if dist_to_nearest < COLLISION_DISTANCE:
            collision = True
            closest_name = "Bill" if dist_bill < dist_bill2 else "Bill2"
            print(f"  COLLISION with {closest_name} at t={elapsed:.1f}s, distance={dist_to_nearest:.2f}m")
            break

        dist_to_goal = math.sqrt((robot_pos[0]-GOAL_X)**2 + (robot_pos[1]-GOAL_Y)**2)
        if dist_to_goal < GOAL_TOLERANCE:
            success = True
            print(f"  GOAL REACHED at t={elapsed:.1f}s")
            break

        # --- Steering: same simple goal-heading logic as b0_baseline_trial.py ---
        angle_to_goal = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
        heading_error = angle_to_goal - robot_heading
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        # Slow down if EITHER pedestrian is inside the safe-distance threshold
        base_speed = MAX_SPEED if dist_to_nearest > SAFE_DISTANCE else MAX_SPEED * 0.3

        turn = TURN_GAIN * heading_error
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
    print(f"  Success={success}, Collision={collision}, MinDist={min_distance:.3f}m, "
          f"PathLen={path_length:.3f}m, Time={travel_time:.2f}s")

    results.append({
        'trial': trial_num,
        'condition': 'B0',
        'scenario': SCENARIO,
        'success': success,
        'collision': collision,
        'min_distance': round(min_distance, 3),
        'path_length': round(path_length, 3),
        'travel_time': round(travel_time, 2),
        'vlm_calls': 0,
        'vlm_fallbacks': 0,
        'avg_vlm_latency': 0
    })

csv_filename = f'results_b0_{SCENARIO}.csv'
with open(csv_filename, 'w', newline='') as f:
    fieldnames = ['trial', 'condition', 'scenario', 'success', 'collision', 'min_distance',
                  'path_length', 'travel_time', 'vlm_calls', 'vlm_fallbacks', 'avg_vlm_latency']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print(f"\n\nAll {NUM_TRIALS} B0 trials complete! Results saved to {csv_filename}")
print("\n--- SUMMARY ---")
success_count = sum(1 for r in results if r['success'])
collision_count = sum(1 for r in results if r['collision'])
print(f"Success rate: {success_count}/{NUM_TRIALS}")
print(f"Collision rate: {collision_count}/{NUM_TRIALS}")
