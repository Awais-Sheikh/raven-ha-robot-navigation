"""
Step 2 Test: Move the robot using Python by controlling its wheel motors.
Run this WHILE CoppeliaSim is open with your scene loaded (sim stopped).
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import time

client = RemoteAPIClient()
sim = client.require('sim')

# Get handles for the robot and its two wheel motors
robot_handle = sim.getObject('/PioneerP3DX')
left_motor = sim.getObject('/PioneerP3DX/leftMotor')
right_motor = sim.getObject('/PioneerP3DX/rightMotor')

print("Found robot and motors. Starting simulation...")

# Start the simulation
sim.startSimulation()

# Move forward for 3 seconds by spinning both wheels at the same speed
sim.setJointTargetVelocity(left_motor, 2.0)
sim.setJointTargetVelocity(right_motor, 2.0)

time.sleep(3)

# Stop the wheels
sim.setJointTargetVelocity(left_motor, 0.0)
sim.setJointTargetVelocity(right_motor, 0.0)

# Check new position
new_position = sim.getObjectPosition(robot_handle, -1)
print(f"Robot's new position after moving: {new_position}")

# Stop the simulation
sim.stopSimulation()

print("Done! If the robot moved forward in CoppeliaSim, control works.")
