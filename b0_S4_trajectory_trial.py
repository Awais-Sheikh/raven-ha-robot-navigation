"""
B0 - S4 Trajectory Trial (SIRF 1 TRIAL - position logging ke saath)
Aapki original b0_multiple_trials_S4.py se adapted.
Trajectory CSV save karega: trajectory_b0_S4.csv
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import time
import math
import csv
from scenarios import get_pedestrian_positions_s4

client = RemoteAPIClient()
sim = client.require('sim')

# ---- CONFIG (original se same) ----
SAFE_DISTANCE = 0.6
MAX_SPEED = 2.0
TURN_GAIN = 4.0
TRIAL_TIME_LIMIT = 90.0
GOAL_TOLERANCE = 0.35
COLLISION_DISTANCE = 0.3
SCENARIO = "S4"
# ------------------------------------

robot_handle = sim.getObject('/PioneerP3DX')
left_motor   = sim.getObject('/PioneerP3DX/leftMotor')
right_motor  = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle  = sim.getObject('/Bill')
bill2_handle = sim.getObject('/Bill2')
goal_handle  = sim.getObject('/goal')

goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]
print(f"B0 Trajectory Trial — Scenario {SCENARIO}")

# Home positions record
sim.startSimulation()
time.sleep(0.2)
robot_home_pos  = sim.getObjectPosition(robot_handle, -1)
robot_home_ori  = sim.getObjectOrientation(robot_handle, -1)
bill_home_pos   = sim.getObjectPosition(bill_handle, -1)
bill2_home_pos  = sim.getObjectPosition(bill2_handle, -1)
sim.stopSimulation()
time.sleep(0.5)


# ---- SINGLE TRIAL ----
print("\n========== B0 TRAJECTORY TRIAL ==========")
sim.startSimulation()
time.sleep(0.2)
sim.setObjectPosition(robot_handle, -1, robot_home_pos)
sim.setObjectOrientation(robot_handle, -1, robot_home_ori)
sim.setObjectPosition(bill_handle,  -1, bill_home_pos)
sim.setObjectPosition(bill2_handle, -1, bill2_home_pos)
time.sleep(0.2)

start_time   = time.time()
path_length  = 0.0
min_distance = float('inf')
collision    = False
success      = False
prev_pos     = sim.getObjectPosition(robot_handle, -1)

# --- Trajectory log list ---
trajectory_log = []

while True:
    elapsed = time.time() - start_time
    if elapsed > TRIAL_TIME_LIMIT:
        print("  Timeout.")
        break

    pos_bill, pos_bill2 = get_pedestrian_positions_s4(elapsed, bill_home_pos, bill2_home_pos, TRIAL_TIME_LIMIT)
    sim.setObjectPosition(bill_handle,  -1, pos_bill)
    sim.setObjectPosition(bill2_handle, -1, pos_bill2)

    robot_pos = sim.getObjectPosition(robot_handle, -1)
    robot_ori = sim.getObjectOrientation(robot_handle, -1)
    robot_heading = robot_ori[2]

    dx = robot_pos[0] - prev_pos[0]
    dy = robot_pos[1] - prev_pos[1]
    path_length += math.sqrt(dx*dx + dy*dy)
    prev_pos = robot_pos

    dist_bill  = math.sqrt((robot_pos[0]-pos_bill[0])**2  + (robot_pos[1]-pos_bill[1])**2)
    dist_bill2 = math.sqrt((robot_pos[0]-pos_bill2[0])**2 + (robot_pos[1]-pos_bill2[1])**2)
    dist_to_nearest = min(dist_bill, dist_bill2)
    min_distance = min(min_distance, dist_to_nearest)

    # --- Position log karo (har step pe) ---
    trajectory_log.append({
        'time':      round(elapsed, 3),
        'robot_x':  round(robot_pos[0], 4),
        'robot_y':  round(robot_pos[1], 4),
        'bill_x':   round(pos_bill[0], 4),
        'bill_y':   round(pos_bill[1], 4),
        'bill2_x':  round(pos_bill2[0], 4),
        'bill2_y':  round(pos_bill2[1], 4),
    })

    if dist_to_nearest < COLLISION_DISTANCE:
        collision = True
        print(f"  COLLISION at t={elapsed:.1f}s")
        break

    dist_to_goal = math.sqrt((robot_pos[0]-GOAL_X)**2 + (robot_pos[1]-GOAL_Y)**2)
    if dist_to_goal < GOAL_TOLERANCE:
        success = True
        print(f"  GOAL REACHED at t={elapsed:.1f}s")
        break

    angle_to_goal  = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
    heading_error  = angle_to_goal - robot_heading
    heading_error  = (heading_error + math.pi) % (2 * math.pi) - math.pi

    base_speed = MAX_SPEED if dist_to_nearest > SAFE_DISTANCE else MAX_SPEED * 0.3
    turn       = TURN_GAIN * heading_error
    sim.setJointTargetVelocity(left_motor,  base_speed - turn)
    sim.setJointTargetVelocity(right_motor, base_speed + turn)
    time.sleep(0.05)

sim.setJointTargetVelocity(left_motor,  0.0)
sim.setJointTargetVelocity(right_motor, 0.0)
sim.stopSimulation()

print(f"  Success={success}, Collision={collision}, MinDist={min_distance:.3f}m, PathLen={path_length:.3f}m")

# --- CSV save ---
csv_file = 'trajectory_b0_S4.csv'
with open(csv_file, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['time','robot_x','robot_y','bill_x','bill_y','bill2_x','bill2_y'])
    writer.writeheader()
    writer.writerows(trajectory_log)

print(f"\nTrajectory saved to: {csv_file}  ({len(trajectory_log)} rows)")
