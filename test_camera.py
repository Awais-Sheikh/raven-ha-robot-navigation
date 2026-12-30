"""
Test: Capture an image from the robot's vision sensor and save it to a file.
Run this WHILE CoppeliaSim is open with your scene loaded.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np

client = RemoteAPIClient()
sim = client.require('sim')

vision_sensor = sim.getObject('/PioneerP3DX/visionSensor')

print("Starting simulation to capture an image...")
sim.startSimulation()

import time
time.sleep(0.5)  # let the sensor render at least one frame

# Capture the image
img, resolution = sim.getVisionSensorImg(vision_sensor)

sim.stopSimulation()

# Convert CoppeliaSim's image format into a normal image file
img_array = np.frombuffer(img, dtype=np.uint8).reshape(resolution[1], resolution[0], 3)
img_array = np.flip(img_array, axis=0)  # CoppeliaSim images are vertically flipped

image = Image.fromarray(img_array, 'RGB')
image.save('test_capture.png')

print(f"Image captured! Resolution: {resolution}")
print("Saved as test_capture.png in this folder.")
