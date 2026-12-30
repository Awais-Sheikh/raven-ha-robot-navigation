"""
Step 3 Test: Move the pedestrian (Bill) in a straight line — simulating a crossing.
Run this WHILE CoppeliaSim is open with your scene loaded (sim stopped).
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import time

client = RemoteAPIClient()
sim = client.require('sim')

# Get the handle for Bill (the pedestrian)
bill_handle = sim.getObject('/Bill')

print("Found Bill. Starting simulation...")
sim.startSimulation()

# Read Bill's starting position
start_pos = sim.getObjectPosition(bill_handle, -1)
print(f"Bill's starting position: {start_pos}")

# Move Bill in a straight line over 3 seconds (simulating crossing the robot's path)
# We'll move him along the Y axis, from y=-1.0 towards y=+1.0
duration = 3.0       # seconds
steps = 30            # how many small movements to make
step_time = duration / steps

start_y = start_pos[1]
end_y = start_y + 2.0   # Bill will walk 2 meters across

for i in range(steps + 1):
    fraction = i / steps
    new_y = start_y + fraction * (end_y - start_y)
    sim.setObjectPosition(bill_handle, -1, [start_pos[0], new_y, start_pos[2]])
    time.sleep(step_time)

end_pos = sim.getObjectPosition(bill_handle, -1)
print(f"Bill's ending position: {end_pos}")

sim.stopSimulation()
print("Done! If Bill walked across the scene in CoppeliaSim, pedestrian movement works.")
