# RAVEN-HA: Reliability-Aware VLM-Guided Human-Aware Robot Navigation

Code and trial results for simulation experiments in CoppeliaSim with a Pioneer P3DX robot.

## Contents
- `*.py`: trial runners for B0 (baseline), B1 (VLM-guided), A1, A2 (ablations) and RAVEN-HA, plus helpers
- `results/`: per-trial CSV files and trajectory figures

## Setup
Requires Python, CoppeliaSim (ZMQ remote API) and a VLM API key.
Set `OPENROUTER_API_KEY` or `GEMINI_API_KEY` as an environment variable.
Scripts write their CSV files to the working folder.
Open `scene/VLM_HumanAware_Navigation_v1.ttt` in CoppeliaSim before running a script.
