"""
S4 Trajectory Plot — teen CSVs se ek figure banata hai
Run karo BAAD MEIN jab teenon trajectory trials complete ho jayein:
  - trajectory_b0_S4.csv
  - trajectory_b1_S4.csv
  - trajectory_ravenha_S4.csv

Output: S4_trajectory_figure.png  (paper mein directly use karein)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---- CSVs load karo ----
b0  = pd.read_csv('trajectory_b0_S4.csv')
b1  = pd.read_csv('trajectory_b1_S4.csv')
rha = pd.read_csv('trajectory_ravenha_S4.csv')

fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='white')
fig.suptitle('S4 (Multiple Pedestrians) — Representative Trajectory Comparison',
             fontsize=14, fontweight='bold', y=1.02)

# ---- Har subplot ke liye settings ----
panels = [
    (axes[0], b0,  'B0 (Conventional)',    '#1f77b4'),
    (axes[1], b1,  'B1 (Unweighted VLM)',  '#ff7f0e'),
    (axes[2], rha, 'RAVEN-HA',             '#2ca02c'),
]

for ax, df, title, robot_color in panels:
    # Robot path
    ax.plot(df['robot_x'], df['robot_y'],
            color=robot_color, linewidth=2.5, label='Robot path', zorder=3)

    # Start aur end markers
    ax.scatter(df['robot_x'].iloc[0],  df['robot_y'].iloc[0],
               color=robot_color, s=80, marker='o', zorder=5, label='Robot start')
    ax.scatter(df['robot_x'].iloc[-1], df['robot_y'].iloc[-1],
               color=robot_color, s=120, marker='*', zorder=5, label='Robot end/goal')

    # Pedestrian 1 (Bill) path
    ax.plot(df['bill_x'], df['bill_y'],
            color='red', linewidth=1.8, linestyle='--', label='Ped 1 (Bill)', zorder=2)
    ax.scatter(df['bill_x'].iloc[0],  df['bill_y'].iloc[0],
               color='red', s=60, marker='o', zorder=4)
    ax.scatter(df['bill_x'].iloc[-1], df['bill_y'].iloc[-1],
               color='red', s=80, marker='x', zorder=4)

    # Pedestrian 2 (Bill2) path
    ax.plot(df['bill2_x'], df['bill2_y'],
            color='darkred', linewidth=1.8, linestyle=':', label='Ped 2 (Bill2)', zorder=2)
    ax.scatter(df['bill2_x'].iloc[0],  df['bill2_y'].iloc[0],
               color='darkred', s=60, marker='o', zorder=4)
    ax.scatter(df['bill2_x'].iloc[-1], df['bill2_y'].iloc[-1],
               color='darkred', s=80, marker='x', zorder=4)

    # Goal marker (robot ka end point)
    ax.scatter(df['robot_x'].iloc[-1], df['robot_y'].iloc[-1],
               color='gold', s=200, marker='*', edgecolors='black',
               linewidths=0.8, zorder=6, label='Goal')

    # Path length annotation
    path_len = float(np.sum(np.sqrt(np.diff(df['robot_x'])**2 + np.diff(df['robot_y'])**2)))
    ax.set_title(f'{title}\nPath Length: {path_len:.3f} m', fontsize=11, fontweight='bold')
    ax.set_xlabel('X position (m)', fontsize=10)
    ax.set_ylabel('Y position (m)', fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc='best')

plt.tight_layout()
plt.savefig('S4_trajectory_figure.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Figure saved: S4_trajectory_figure.png")
plt.show()
