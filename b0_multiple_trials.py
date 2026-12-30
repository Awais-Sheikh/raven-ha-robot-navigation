"""
B0 - Baseline Navigation: Run Multiple Trials Automatically
Runs the B0 trial 30 times in a row and saves results to results_b0_<SCENARIO>.csv
Between trials, the robot and Bill are reset to their original starting positions.

Bill's movement now comes from scenarios.py (shared across B0/B1/RAVEN-HA) so
all three conditions see identical pedestrian behaviour for a given scenario.
Set SCENARIO inside scenarios.py before running a batch of trials.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import time
import math
import csv
from scenarios import get_pedestrian_position, SCENARIO

client = RemoteAPIClient()
sim = client.require('sim')

# ---- CONFIG ----
SAFE_DISTANCE = 0.6
MAX_SPEED = 2.0
TURN_GAIN = 4.0
TRIAL_TIME_LIMIT = 30.0
GOAL_TOLERANCE = 0.2
COLLISION_DISTANCE = 0.3
NUM_TRIALS = 30
# -----------------------------------------------------------

robot_handle = sim.getObject('/PioneerP3DX')
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle = sim.getObject('/Bill')
goal_handle = sim.getObject('/goal')

goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]
print(f"Goal position: x={GOAL_X:.3f}, y={GOAL_Y:.3f}")
print(f"Running scenario: {SCENARIO}")

# Record the ORIGINAL starting positions so we can reset between trials
sim.startSimulation()
time.sleep(0.2)
robot_home_pos = sim.getObjectPosition(robot_handle, -1)
robot_home_ori = sim.getObjectOrientation(robot_handle, -1)
bill_home_pos = sim.getObjectPosition(bill_handle, -1)
sim.stopSimulation()
time.sleep(0.5)

print(f"Robot home position: {robot_home_pos}")
print(f"Bill home position: {bill_home_pos}")

results = []

for trial_num in range(1, NUM_TRIALS + 1):
    print(f"\n========== TRIAL {trial_num} of {NUM_TRIALS} ==========")

    sim.startSimulation()
    time.sleep(0.2)

    # Reset robot and Bill to home positions
    sim.setObjectPosition(robot_handle, -1, robot_home_pos)
    sim.setObjectOrientation(robot_handle, -1, robot_home_ori)
    sim.setObjectPosition(bill_handle, -1, bill_home_pos)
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
            print("Timeout reached.")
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

        dist_to_bill = math.sqrt(
            (robot_pos[0]-bill_pos[0])**2 + (robot_pos[1]-bill_pos[1])**2
        )
        min_distance = min(min_distance, dist_to_bill)

        if dist_to_bill < COLLISION_DISTANCE:
            collision = True
            print(f"COLLISION at t={elapsed:.1f}s")
            break

        dist_to_goal = math.sqrt(
            (robot_pos[0]-GOAL_X)**2 + (robot_pos[1]-GOAL_Y)**2
        )
        if dist_to_goal < GOAL_TOLERANCE:
            success = True
            print(f"GOAL REACHED at t={elapsed:.1f}s")
            break

        angle_to_goal = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
        heading_error = angle_to_goal - robot_heading
        heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

        base_speed = MAX_SPEED if dist_to_bill > SAFE_DISTANCE else MAX_SPEED * 0.3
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

    print(f"Success={success}, Collision={collision}, MinDist={min_distance:.3f}m, "
          f"PathLen={path_length:.3f}m, Time={travel_time:.2f}s")

    results.append({
        'trial': trial_num,
        'condition': 'B0',
        'scenario': SCENARIO,
        'success': success,
        'collision': collision,
        'min_distance': round(min_distance, 3),
        'path_length': round(path_length, 3),
        'travel_time': round(travel_time, 2)
    })

# Save all results to CSV
csv_filename = f'results_b0_{SCENARIO}.csv'
with open(csv_filename, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['trial', 'condition', 'scenario', 'success', 'collision',
                                             'min_distance', 'path_length', 'travel_time'])
    writer.writeheader()
    writer.writerows(results)

print(f"\n\nAll {NUM_TRIALS} trials complete! Results saved to {csv_filename}")
print("\n--- SUMMARY ---")
success_count = sum(1 for r in results if r['success'])
collision_count = sum(1 for r in results if r['collision'])
print(f"Success rate: {success_count}/{NUM_TRIALS}")
print(f"Collision rate: {collision_count}/{NUM_TRIALS}")
