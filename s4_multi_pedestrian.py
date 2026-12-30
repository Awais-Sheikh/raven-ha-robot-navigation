"""
s4_multi_pedestrian.py

S4 (multiple pedestrians) scenario support for the RAVEN-HA / B0 / B1
trial scripts (RAVEN-HA paper, Section 2.12 - Dynamic pedestrian scenarios).

Extends the existing single-pedestrian ("Bill") tracking used in S1/S2
to a two-pedestrian ("Bill", "Bill2") case, per the CoppeliaSim manual
scene-edit steps already completed:
    - Bill  : x = 0.2  (start)
    - Bill2 : x = -0.5 (start), on its own trajectory direction

Assumes the modern CoppeliaSim ZeroMQ Remote API
(`pip install coppeliasim-zmqremoteapi-client`). If your existing
B0/B1/RAVEN-HA scripts use the legacy `sim.simxGetObjectPosition(...)`
API instead, tell me and I'll port this file to match.

Usage from an existing trial script:

    from s4_multi_pedestrian import PedestrianGroup, S4_CONFIG

    peds = PedestrianGroup(sim, S4_CONFIG["objects"])
    ...
    for step in trial_loop:
        peds.update()
        context = peds.build_vlm_context(robot_pose)
        min_dist = peds.min_distance_to(robot_pose)
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Scenario configuration
# ---------------------------------------------------------------------------
# Edit these to match the exact scene-edit values you set manually in
# CoppeliaSim (Step 1 of the S4 setup: Bill x=0.2, Bill2 x=-0.5, plus
# whatever direction/waypoint each was given).

S4_CONFIG = {
    "scenario_id": "S4",
    "description": "multiple pedestrians",
    "objects": {
        "Bill":  {"start_x": 0.2,  "direction": "toward_robot"},
        "Bill2": {"start_x": -0.5, "direction": "cross_path"},
    },
    # Safety / social-cost thresholds reused from S1/S2 unless you have
    # scenario-specific overrides in your protocol freeze (Section 2.20).
    "min_safe_distance_m": 0.45,
    "observation_hz": 2.0,
}


# ---------------------------------------------------------------------------
# Per-pedestrian state
# ---------------------------------------------------------------------------

@dataclass
class PedestrianState:
    name: str
    handle: int
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    prev_position: Optional[Tuple[float, float, float]] = None
    prev_time: Optional[float] = None
    velocity: Tuple[float, float] = (0.0, 0.0)   # (vx, vy), m/s
    motion_state: str = "uncertain"               # matches VLM mt vocabulary

    def refresh(self, sim, now: float):
        pos = sim.getObjectPosition(self.handle, -1)  # world frame
        if self.prev_position is not None and self.prev_time is not None:
            dt = max(now - self.prev_time, 1e-3)
            vx = (pos[0] - self.prev_position[0]) / dt
            vy = (pos[1] - self.prev_position[1]) / dt
            self.velocity = (vx, vy)
            self.motion_state = self._classify_motion(vx, vy)
        self.prev_position = self.position
        self.prev_time = now
        self.position = tuple(pos)

    @staticmethod
    def _classify_motion(vx: float, vy: float, eps: float = 0.03) -> str:
        speed = math.hypot(vx, vy)
        if speed < eps:
            return "stationary"
        # Coarse heading-based classification; refine against your
        # actual robot heading if you want "approaching" vs "crossing"
        # to be robot-relative rather than world-frame.
        heading = math.degrees(math.atan2(vy, vx))
        if -45 <= heading <= 45:
            return "moving_same_direction"
        elif 135 <= abs(heading) <= 180:
            return "approaching"
        else:
            return "crossing"


# ---------------------------------------------------------------------------
# Multi-pedestrian group tracker
# ---------------------------------------------------------------------------

class PedestrianGroup:
    """Tracks an arbitrary number of pedestrians for a scenario.

    S1/S2 used a single Bill instance; S4 needs N>=2. This class keeps
    the per-pedestrian bookkeeping identical to the S1/S2 trajectory
    module, but exposes aggregated helpers (nearest pedestrian, VLM
    multi-human context block, min clearance) that S1/S2's single-actor
    code didn't need.
    """

    def __init__(self, sim, object_config: Dict[str, dict]):
        self.sim = sim
        self.pedestrians: List[PedestrianState] = []
        for name in object_config:
            handle = sim.getObject(f"/{name}")
            self.pedestrians.append(PedestrianState(name=name, handle=handle))

    def update(self):
        now = time.time()
        for ped in self.pedestrians:
            ped.refresh(self.sim, now)

    def min_distance_to(self, robot_xy: Tuple[float, float]) -> Tuple[float, str]:
        """Returns (min_distance, name_of_closest_pedestrian)."""
        best_dist = float("inf")
        best_name = None
        for ped in self.pedestrians:
            d = math.hypot(ped.position[0] - robot_xy[0], ped.position[1] - robot_xy[1])
            if d < best_dist:
                best_dist = d
                best_name = ped.name
        return best_dist, best_name

    def build_vlm_context(self, robot_xy: Tuple[float, float]) -> List[dict]:
        """Builds one structured context entry per pedestrian, matching
        the ht/mt/pt/qt fields described in paper Section 2.3, so the
        existing VLM prompt/validation layer (Section 2.4) can be
        extended from one human to a list of humans without changing
        its field vocabulary.
        """
        entries = []
        for ped in self.pedestrians:
            rel_x = ped.position[0] - robot_xy[0]
            rel_y = ped.position[1] - robot_xy[1]
            entries.append({
                "id": ped.name,
                "ht": True,                       # presence
                "mt": ped.motion_state,            # motion state
                "pt": {"rel_x": round(rel_x, 3), "rel_y": round(rel_y, 3)},
                "distance_m": round(math.hypot(rel_x, rel_y), 3),
            })
        return entries

    def any_below_safe_distance(self, robot_xy: Tuple[float, float],
                                 threshold_m: float = S4_CONFIG["min_safe_distance_m"]) -> bool:
        min_dist, _ = self.min_distance_to(robot_xy)
        return min_dist < threshold_m


# ---------------------------------------------------------------------------
# Trial-script integration helper
# ---------------------------------------------------------------------------

def make_scenario_runner(condition: str):
    """Returns a minimal per-step callback for a given condition
    ("B0", "B1", or "RAVEN-HA"), so the S4 scenario can be dropped into
    whichever trial-loop shape your existing B0/B1/RAVEN-HA scripts use.

    B0 ignores VLM context entirely; B1 and RAVEN-HA both consume
    peds.build_vlm_context(...), differing only in whether reliability
    weighting (Section 2.6-2.7) is applied downstream -- that logic
    should already live in your existing B1 / RAVEN-HA cost functions,
    so this helper only standardises what S4 hands them.
    """
    def step(peds: PedestrianGroup, robot_xy: Tuple[float, float]) -> dict:
        peds.update()
        min_dist, closest = peds.min_distance_to(robot_xy)
        result = {
            "scenario": "S4",
            "condition": condition,
            "min_human_distance": min_dist,
            "closest_pedestrian": closest,
            "unsafe": min_dist < S4_CONFIG["min_safe_distance_m"],
        }
        if condition != "B0":
            result["vlm_context"] = peds.build_vlm_context(robot_xy)
        return result
    return step


if __name__ == "__main__":
    # Smoke-test scaffold -- run this with CoppeliaSim open and the S4
    # scene loaded (Bill + Bill2 present) to sanity-check object handles
    # and the tracking loop before wiring it into a real trial script.
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient

    client = RemoteAPIClient()
    sim = client.require('sim')

    peds = PedestrianGroup(sim, S4_CONFIG["objects"])
    robot_handle = sim.getObject('/PioneerP3DX')  # adjust to your robot's object name

    print(f"Tracking {len(peds.pedestrians)} pedestrians for S4: "
          f"{[p.name for p in peds.pedestrians]}")

    for i in range(20):
        peds.update()
        robot_pos = sim.getObjectPosition(robot_handle, -1)
        min_dist, closest = peds.min_distance_to((robot_pos[0], robot_pos[1]))
        print(f"t={i:02d}  min_dist={min_dist:.3f}m  closest={closest}")
        time.sleep(1.0 / S4_CONFIG["observation_hz"])
