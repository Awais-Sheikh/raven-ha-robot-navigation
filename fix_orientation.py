"""
Set the vision sensor's orientation via Python (relative to the robot),
then immediately capture an image to check if it's working.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np
import math
import time

client = RemoteAPIClient()
sim = client.require('sim')

vision_sensor = sim.getObject('/PioneerP3DX/visionSensor')
robot_handle = sim.getObject('/PioneerP3DX')

# Set orientation relative to the robot (parent frame): looking forward, horizontal
# Try Beta = -90 degrees first
alpha = 0
beta = math.radians(75)
gamma = 0

sim.setObjectOrientation(vision_sensor, robot_handle, [alpha, beta, gamma])
sim.setObjectPosition(vision_sensor, robot_handle, [0.15, 0.0, 0.5])
print(f"Set sensor orientation to alpha=0, beta=-90, gamma=0 (relative to robot)")

sim.startSimulation()
time.sleep(1.0)

img, resolution = sim.getVisionSensorImg(vision_sensor)
sim.stopSimulation()

img_array = np.frombuffer(img, dtype=np.uint8).reshape(resolution[1], resolution[0], 3)
img_array = np.flip(img_array, axis=0)

print(f"Pixel value range: min={img_array.min()}, max={img_array.max()}, mean={img_array.mean():.2f}")

image = Image.fromarray(img_array, 'RGB')
image.save('test_capture3.png')
print("Saved as test_capture3.png")

if img_array.mean() == 0:
    print("\nStill black. Will need to try a different angle.")
else:
    print("\nSUCCESS! Image is not black anymore.")
