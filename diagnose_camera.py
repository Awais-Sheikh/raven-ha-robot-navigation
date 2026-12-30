"""
Diagnostic: Capture an image and check if it's truly black or just has low values.
Also prints robot and Bill positions to check if Bill is in the camera's view.
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np
import time

client = RemoteAPIClient()
sim = client.require('sim')

vision_sensor = sim.getObject('/PioneerP3DX/visionSensor')
robot_handle = sim.getObject('/PioneerP3DX')
bill_handle = sim.getObject('/Bill')

sim.startSimulation()
time.sleep(1.0)  # give it a bit more time to render

robot_pos = sim.getObjectPosition(robot_handle, -1)
robot_ori = sim.getObjectOrientation(robot_handle, -1)
bill_pos = sim.getObjectPosition(bill_handle, -1)
sensor_pos = sim.getObjectPosition(vision_sensor, -1)
sensor_ori = sim.getObjectOrientation(vision_sensor, -1)

print(f"Robot position: {robot_pos}, orientation: {robot_ori}")
print(f"Bill position: {bill_pos}")
print(f"Sensor world position: {sensor_pos}, orientation: {sensor_ori}")

img, resolution = sim.getVisionSensorImg(vision_sensor)

sim.stopSimulation()

img_array = np.frombuffer(img, dtype=np.uint8).reshape(resolution[1], resolution[0], 3)
img_array = np.flip(img_array, axis=0)

print(f"\nImage resolution: {resolution}")
print(f"Pixel value range: min={img_array.min()}, max={img_array.max()}, mean={img_array.mean():.2f}")

image = Image.fromarray(img_array, 'RGB')
image.save('test_capture2.png')
print("Saved as test_capture2.png")
