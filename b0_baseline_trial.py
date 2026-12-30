"""
B0 - Baseline Navigation Test
Robot moves toward a goal position while Bill (pedestrian) crosses its path.
Robot slows/stops if Bill gets too close (simple safety rule, no VLM).
Robot steers toward the goal using its own heading.
Logs data at the end: success, collision, min distance, path length, time.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import time
import math

client = RemoteAPIClient()
sim = client.require('sim')

# ---- CONFIG ----
SAFE_DISTANCE = 0.6       # meters - robot will slow down if closer than this
MAX_SPEED = 2.0
TURN_GAIN = 4.0            # how sharply the robot turns toward the goal
TRIAL_TIME_LIMIT = 30.0    # seconds - max time before timeout
GOAL_TOLERANCE = 0.2       # meters - how close counts as "reached goal"
COLLISION_DISTANCE = 0.3   # meters
# -----------------------------------------------------------

robot_handle = sim.getObject('/PioneerP3DX')
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle = sim.getObject('/Bill')
goal_handle = sim.getObject('/goal')

# Read the goal position directly from the scene (no more guessing coordinates)
goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]
print(f"Goal position read from scene: x={GOAL_X:.3f}, y={GOAL_Y:.3f}")

print("Starting B0 baseline trial...")
sim.startSimulation()

start_time = time.time()
path_length = 0.0
min_distance = float('inf')
collision = False
success = False

prev_pos = sim.getObjectPosition(robot_handle, -1)

# Bill will walk a straight line across the robot's path during the trial
bill_start = sim.getObjectPosition(bill_handle, -1)
bill_start_y = bill_start[1]
bill_end_y = bill_start_y + 2.0
bill_duration = TRIAL_TIME_LIMIT

while True:
    elapsed = time.time() - start_time
    if elapsed > TRIAL_TIME_LIMIT:
        print("Timeout reached.")
        break

    # --- Move Bill along his path ---
    fraction = min(elapsed / bill_duration, 1.0)
    bill_y = bill_start_y + fraction * (bill_end_y - bill_start_y)
    sim.setObjectPosition(bill_handle, -1, [bill_start[0], bill_y, bill_start[2]])

    # --- Read current robot position and orientation ---
    robot_pos = sim.getObjectPosition(robot_handle, -1)
    robot_ori = sim.getObjectOrientation(robot_handle, -1)  # [alpha, beta, gamma]
    robot_heading = robot_ori[2]  # gamma = rotation around Z (yaw)

    bill_pos = sim.getObjectPosition(bill_handle, -1)

    # --- Track path length ---
    dx = robot_pos[0] - prev_pos[0]
    dy = robot_pos[1] - prev_pos[1]
    path_length += math.sqrt(dx*dx + dy*dy)
    prev_pos = robot_pos

    # --- Distance between robot and Bill ---
    dist_to_bill = math.sqrt(
        (robot_pos[0]-bill_pos[0])**2 + (robot_pos[1]-bill_pos[1])**2
    )
    min_distance = min(min_distance, dist_to_bill)

    # --- Collision check ---
    if dist_to_bill < COLLISION_DISTANCE:
        collision = True
        print(f"COLLISION at t={elapsed:.1f}s, distance={dist_to_bill:.2f}m")
        break

    # --- Goal check ---
    dist_to_goal = math.sqrt(
        (robot_pos[0]-GOAL_X)**2 + (robot_pos[1]-GOAL_Y)**2
    )
    if dist_to_goal < GOAL_TOLERANCE:
        success = True
        print(f"GOAL REACHED at t={elapsed:.1f}s")
        break

    # --- Steering: compute heading error between robot's facing direction and goal ---
    angle_to_goal = math.atan2(GOAL_Y - robot_pos[1], GOAL_X - robot_pos[0])
    heading_error = angle_to_goal - robot_heading
    # Normalize to [-pi, pi]
    heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

    # Base forward speed - slower if Bill is close
    base_speed = MAX_SPEED if dist_to_bill > SAFE_DISTANCE else MAX_SPEED * 0.3

    # Differential drive: turn by adjusting each wheel's speed
    turn = TURN_GAIN * heading_error
    left_speed = base_speed - turn
    right_speed = base_speed + turn

    sim.setJointTargetVelocity(left_motor, left_speed)
    sim.setJointTargetVelocity(right_motor, right_speed)

    time.sleep(0.05)

sim.setJointTargetVelocity(left_motor, 0.0)
sim.setJointTargetVelocity(right_motor, 0.0)
sim.stopSimulation()

travel_time = time.time() - start_time

print("\n--- TRIAL RESULTS ---")
print(f"Success: {success}")
print(f"Collision: {collision}")
print(f"Min distance to Bill: {min_distance:.3f} m")
print(f"Path length: {path_length:.3f} m")
print(f"Travel time: {travel_time:.2f} s")
