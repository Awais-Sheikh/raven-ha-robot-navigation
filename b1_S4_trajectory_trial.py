"""
B1 - S4 Trajectory Trial (SIRF 1 TRIAL - position logging ke saath)
Aapki original b1_S4_multiple_trials.py se adapted.
Trajectory CSV save karega: trajectory_b1_S4.csv
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from PIL import Image
import numpy as np
import requests, base64, io, threading, json, math, time, csv
from config import OPENROUTER_API_KEY, OPENROUTER_MODEL
from scenarios import get_pedestrian_positions_s4

client = RemoteAPIClient()
sim = client.require('sim')

# ---- CONFIG ----
MAX_SPEED        = 2.0
TURN_GAIN        = 4.0
TRIAL_TIME_LIMIT = 90.0
GOAL_TOLERANCE   = 0.35
COLLISION_DISTANCE = 0.3
VLM_CALL_INTERVAL  = 5.0
REQUEST_TIMEOUT_S  = 20.0
CONTROL_TICK_S     = 0.05
SCENARIO           = "S4"
OPENROUTER_URL     = "https://openrouter.ai/api/v1/chat/completions"
# ----------------

robot_handle  = sim.getObject('/PioneerP3DX')
left_motor    = sim.getObject('/PioneerP3DX/leftMotor')
right_motor   = sim.getObject('/PioneerP3DX/rightMotor')
bill_handle   = sim.getObject('/Bill')
bill2_handle  = sim.getObject('/Bill2')
goal_handle   = sim.getObject('/goal')
vision_sensor = sim.getObject('/PioneerP3DX/visionSensor')

goal_pos = sim.getObjectPosition(goal_handle, -1)
GOAL_X, GOAL_Y = goal_pos[0], goal_pos[1]
print(f"B1 Trajectory Trial — Scenario {SCENARIO}")

VLM_PROMPT = """You are a safety perception module for a mobile robot. Look at this image from the robot's camera.
Respond ONLY with a valid JSON object (no other text) in this exact format:
{"pedestrian_visible": true or false, "risk_level": "low" or "medium" or "high", "recommended_action": "proceed" or "slow_down" or "stop"}
"""

def capture_image():
    img, res = sim.getVisionSensorImg(vision_sensor)
    arr = np.frombuffer(img, dtype=np.uint8).reshape(res[1], res[0], 3)
    return Image.fromarray(np.flip(arr, axis=0), 'RGB')

def image_to_base64(pil_image):
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def query_vlm(pil_image):
    t0 = time.time()
    b64 = image_to_base64(pil_image)
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": OPENROUTER_MODEL, "messages": [{"role": "user", "content": [
        {"type": "text", "text": VLM_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
    ]}], "reasoning": {"effort": "low"}, "provider": {"sort": "throughput"}}
    for attempt in range(3):
        try:
            r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT_S)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            if text.startswith("```"): text = text.strip("`")[4:].strip()
            return json.loads(text), time.time()-t0
        except requests.exceptions.HTTPError as e:
            if e.response and e.response.status_code == 429 and attempt < 2:
                time.sleep(2.0*(attempt+1)); continue
            return None, time.time()-t0
        except Exception:
            return None, time.time()-t0
    return None, time.time()-t0

class VLMWorker:
    def __init__(self):
        self.thread=None; self._result=None; self._latency=None
        self._finished=False; self._collected=True
    def busy(self): return self.thread is not None and self.thread.is_alive()
    def start(self, img):
        self._finished=False; self._collected=False
        self.thread=threading.Thread(target=self._run, args=(img,), daemon=True); self.thread.start()
    def _run(self, img):
        self._result, self._latency = query_vlm(img); self._finished=True
    def collect(self):
        if self._finished and not self._collected:
            self._collected=True; return self._result, self._latency
        return None

# Home positions
sim.startSimulation(); time.sleep(0.2)
robot_home_pos  = sim.getObjectPosition(robot_handle, -1)
robot_home_ori  = sim.getObjectOrientation(robot_handle, -1)
bill_home_pos   = sim.getObjectPosition(bill_handle, -1)
bill2_home_pos  = sim.getObjectPosition(bill2_handle, -1)
sim.stopSimulation(); time.sleep(0.5)

# ---- SINGLE TRIAL ----
print("\n========== B1 TRAJECTORY TRIAL ==========")
sim.startSimulation(); time.sleep(0.2)
sim.setObjectPosition(robot_handle, -1, robot_home_pos)
sim.setObjectOrientation(robot_handle, -1, robot_home_ori)
sim.setObjectPosition(bill_handle,  -1, bill_home_pos)
sim.setObjectPosition(bill2_handle, -1, bill2_home_pos)
time.sleep(0.2)

start_time=time.time(); path_length=0.0; min_distance=float('inf')
collision=False; success=False; vlm_calls=0; fallback_count=0
prev_pos=sim.getObjectPosition(robot_handle,-1)
last_vlm_call_time=-999; current_action="slow_down"
worker=VLMWorker()
trajectory_log=[]

while True:
    elapsed=time.time()-start_time
    if elapsed>TRIAL_TIME_LIMIT: print("  Timeout."); break

    pos_bill, pos_bill2 = get_pedestrian_positions_s4(elapsed, bill_home_pos, bill2_home_pos, TRIAL_TIME_LIMIT)
    sim.setObjectPosition(bill_handle,  -1, pos_bill)
    sim.setObjectPosition(bill2_handle, -1, pos_bill2)

    robot_pos=sim.getObjectPosition(robot_handle,-1)
    robot_ori=sim.getObjectOrientation(robot_handle,-1)
    robot_heading=robot_ori[2]

    dx=robot_pos[0]-prev_pos[0]; dy=robot_pos[1]-prev_pos[1]
    path_length+=math.sqrt(dx*dx+dy*dy); prev_pos=robot_pos

    dist_bill  = math.sqrt((robot_pos[0]-pos_bill[0])**2+(robot_pos[1]-pos_bill[1])**2)
    dist_bill2 = math.sqrt((robot_pos[0]-pos_bill2[0])**2+(robot_pos[1]-pos_bill2[1])**2)
    dist_to_nearest=min(dist_bill,dist_bill2)
    min_distance=min(min_distance,dist_to_nearest)

    # --- Trajectory log ---
    trajectory_log.append({
        'time':     round(elapsed,3),
        'robot_x':  round(robot_pos[0],4), 'robot_y': round(robot_pos[1],4),
        'bill_x':   round(pos_bill[0],4),  'bill_y':  round(pos_bill[1],4),
        'bill2_x':  round(pos_bill2[0],4), 'bill2_y': round(pos_bill2[1],4),
    })

    if dist_to_nearest<COLLISION_DISTANCE: collision=True; print(f"  COLLISION at t={elapsed:.1f}s"); break
    if math.sqrt((robot_pos[0]-GOAL_X)**2+(robot_pos[1]-GOAL_Y)**2)<GOAL_TOLERANCE:
        success=True; print(f"  GOAL REACHED at t={elapsed:.1f}s"); break

    if (not worker.busy()) and (elapsed-last_vlm_call_time>=VLM_CALL_INTERVAL):
        last_vlm_call_time=elapsed; worker.start(capture_image())

    collected=worker.collect()
    if collected is not None:
        result,latency=collected; vlm_calls+=1
        if result is not None:
            ped_seen=result.get("pedestrian_visible",False)
            current_action=result.get("recommended_action","proceed") if ped_seen else "proceed"
        else:
            fallback_count+=1; current_action="slow_down"

    angle_to_goal=math.atan2(GOAL_Y-robot_pos[1],GOAL_X-robot_pos[0])
    heading_error=angle_to_goal-robot_heading
    heading_error=(heading_error+math.pi)%(2*math.pi)-math.pi
    base_speed=0.0 if current_action=="stop" else MAX_SPEED*0.3 if current_action=="slow_down" else MAX_SPEED
    turn=TURN_GAIN*heading_error if base_speed>0 else 0
    sim.setJointTargetVelocity(left_motor,  base_speed-turn)
    sim.setJointTargetVelocity(right_motor, base_speed+turn)
    time.sleep(CONTROL_TICK_S)

sim.setJointTargetVelocity(left_motor,0.0); sim.setJointTargetVelocity(right_motor,0.0)
sim.stopSimulation()
print(f"  Success={success}, Collision={collision}, MinDist={min_distance:.3f}m, PathLen={path_length:.3f}m")

csv_file='trajectory_b1_S4.csv'
with open(csv_file,'w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['time','robot_x','robot_y','bill_x','bill_y','bill2_x','bill2_y'])
    writer.writeheader(); writer.writerows(trajectory_log)
print(f"\nTrajectory saved to: {csv_file}  ({len(trajectory_log)} rows)")
