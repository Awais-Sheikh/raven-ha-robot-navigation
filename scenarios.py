"""
scenarios.py
Shared pedestrian-trajectory definitions for S1-S6.

WHY THIS FILE EXISTS:
Your b0/b1/ravenha scripts each had their own copy of Bill's movement
code. If you edit each one separately for a new scenario, B0/B1/RAVEN-HA
might end up moving Bill slightly differently -> unfair comparison.
This file is the SINGLE source of truth: all three trial scripts import
from here, so Bill behaves identically across conditions for a given
scenario.

HOW TO USE:
1. Put this file in the same folder as your other scripts.
2. In b0_multiple_trials.py, b1_multiple_trials.py, and
   ravenha_multiple_trials.py, add this import near the top:

       from scenarios import get_pedestrian_position, SCENARIO

3. Find this block in each script (it appears once, inside the while loop):

       fraction = min(elapsed / bill_duration, 1.0)
       bill_y = bill_start_y + fraction * (bill_end_y - bill_start_y)
       sim.setObjectPosition(bill_handle, -1, [bill_home_pos[0], bill_y, bill_home_pos[2]])

   and REPLACE it with:

       bill_new_pos = get_pedestrian_position(SCENARIO, elapsed, bill_home_pos, TRIAL_TIME_LIMIT)
       sim.setObjectPosition(bill_handle, -1, bill_new_pos)

4. Before running a batch of 30+30+30 trials for a given scenario,
   set SCENARIO below to "S2", "S3", "S5", or "S6" (S4 needs extra
   setup -- see the note at the bottom of this file).
5. Also update each script's CSV output filename and the 'condition'
   dict to include the scenario name, e.g. results_b0_S2.csv, so you
   don't overwrite your S1 results. (Exact instructions below.)

DO NOT change SCENARIO in the middle of a 30-trial run -- all 30
trials for a condition must use the same scenario.
"""

import math

# ---- SET THIS BEFORE EACH BATCH OF TRIALS, THEN DON'T TOUCH IT MID-RUN ----
SCENARIO = "S4"   # one of: "S1", "S2", "S3", "S4", "S5", "S6"
# -----------------------------------------------------------------------------


def get_pedestrian_position(scenario, elapsed, home_pos, duration):
    """
    Returns Bill's [x, y, z] position at a given elapsed time (seconds)
    into the trial.

    home_pos = Bill's starting [x, y, z], recorded once when the trial
               starts (same as your existing bill_home_pos).
    duration = TRIAL_TIME_LIMIT from the calling script. Bill always
               finishes his walk within the first 8 seconds regardless
               of the trial's time limit, matching your original S1 pacing
               (bill_end_y = bill_start_y + 2.0 over ~8s in your S1 script's
               effective walking window).
    """
    x0, y0, z0 = home_pos
    WALK_DURATION = 8.0  # seconds for Bill to complete his walk
    fraction = min(elapsed / WALK_DURATION, 1.0)

    if scenario == "S1":
        # Single-pedestrian crossing: straight line, perpendicular to the
        # robot's path (this matches your existing/original behaviour).
        y = y0 + fraction * 2.0
        return [x0, y, z0]

    elif scenario == "S2":
        # Same-direction: Bill walks parallel to the robot's direction of
        # travel (toward the goal), not across it. The robot must keep a
        # safe following/passing distance instead of a crossing gap.
        x = x0 + fraction * 2.0
        return [x, y0, z0]

    elif scenario == "S3":
        # Opposing: Bill walks toward the robot's starting position, head-on
        # along the robot's direction of travel -- the robot must decide to
        # pass left/right rather than just slow for a crossing.
        x = x0 - fraction * 2.0
        return [x, y0, z0]

    elif scenario == "S5":
        # Variable-speed: same crossing geometry as S1, but Bill's speed is
        # NOT constant -- he eases in, moves fastest in the middle, and eases
        # out (like a real pedestrian accelerating/decelerating), instead of
        # linear motion. This tests whether the reliability mechanism reacts
        # to genuinely changing motion rather than a fixed-rate crossing.
        eased = 0.5 - 0.5 * math.cos(fraction * math.pi)  # smooth S-curve, 0->1
        y = y0 + eased * 2.0
        return [x0, y, z0]

    elif scenario == "S6":
        # Ambiguous: Bill starts crossing, stops/hesitates partway (as if
        # unsure whether to continue), then resumes and finishes crossing.
        # This tests behaviour under a genuinely ambiguous, non-monotonic
        # motion pattern -- the "uncertain" case your VLM prompt already
        # has a category for.
        if fraction < 0.4:
            y = y0 + (fraction / 0.4) * 1.0          # walks to the midpoint
        elif fraction < 0.7:
            y = y0 + 1.0                              # pauses (hesitates)
        else:
            remaining = (fraction - 0.7) / 0.3
            y = y0 + 1.0 + remaining * 1.0             # finishes crossing
        return [x0, y, z0]

    else:
        raise ValueError(
            f"Unknown scenario '{scenario}'. Use S1, S2, S3, S4, S5, or S6."
        )


def get_pedestrian_positions_s4(elapsed, home_pos_1, home_pos_2, duration):
    """
    S4 (multiple pedestrians): two independent pedestrians interact with the
    robot simultaneously.
      - Bill  (home_pos_1): performs the same perpendicular crossing as S1.
      - Bill2 (home_pos_2): walks toward the robot's starting area from the
        opposite direction (an opposing pedestrian, like S3), at the same
        time as Bill's crossing.
    Returns (pos_bill, pos_bill2), each an [x, y, z] list.
    """
    WALK_DURATION = 8.0
    fraction = min(elapsed / WALK_DURATION, 1.0)

    x1, y1, z1 = home_pos_1
    y_bill = y1 + fraction * 2.0
    pos_bill = [x1, y_bill, z1]

    x2, y2, z2 = home_pos_2
    x_bill2 = x2 - fraction * 2.0
    pos_bill2 = [x_bill2, y2, z2]

    return pos_bill, pos_bill2
