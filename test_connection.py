"""
Step 1 Test: Confirm Python can talk to CoppeliaSim.
Run this WHILE CoppeliaSim is open with your scene loaded.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# Connect to CoppeliaSim
client = RemoteAPIClient()
sim = client.require('sim')

print("Connected to CoppeliaSim successfully!")

# Try to find your robot object in the scene
# Replace 'Pioneer_p3dx' with the EXACT name of your robot object
# (check the name in CoppeliaSim's Scene Hierarchy panel on the left)
robot_name = '/PioneerP3DX'  # <-- change this to match your scene

try:
    robot_handle = sim.getObject(robot_name)
    print(f"Found robot! Handle ID: {robot_handle}")

    # Get its current position
    position = sim.getObjectPosition(robot_handle, -1)
    print(f"Robot position (x, y, z): {position}")

except Exception as e:
    print(f"Could not find object '{robot_name}'.")
    print("Check the exact name in CoppeliaSim's Scene Hierarchy panel.")
    print(f"Error detail: {e}")