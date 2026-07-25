"""Shared state-space definition for AMPORA.

AMPORA treats a CI/CD + MLOps pipeline as the environment a mobile robot
navigates. The mapping used throughout Assignment 1 and Assignment 2:

    robot pose (x, y, theta)  ->  (pipeline stage, security posture, strategy)
    range sensor reading      ->  security scanner probe score z in [0, 1]
    occupancy grid            ->  per-cell probability of a vulnerability hotspot
    obstacle appearing        ->  a CVE firing and spiking an edge cost
    path to goal              ->  cheapest route through the remediation workflow

Every module in ampora_core is plain Python plus numpy. Nothing here imports
rclpy, so the algorithms can be unit tested on any machine, with or without a
ROS2 installation.
"""

import numpy as np

# --------------------------------------------------------------------------
# State space
# --------------------------------------------------------------------------

STAGES = ['Commit', 'Build', 'Scan', 'Train', 'Validate', 'Deploy', 'Monitor']
N_STAGES = len(STAGES)

POSTURE_BINS = ['Critical', 'Poor', 'Moderate', 'Good', 'Excellent']
N_POSTURE = len(POSTURE_BINS)

# Posture score runs 0-10 and is discretised into the bins above.
POSTURE_EDGES = np.linspace(0, 10, N_POSTURE + 1)

STAGE_IDX = {name: i for i, name in enumerate(STAGES)}


def posture_to_bin(score):
    """Map a continuous posture score in [0, 10] onto a posture bin index."""
    return int(np.clip(np.digitize(score, POSTURE_EDGES[1:-1]), 0, N_POSTURE - 1))


# Expected scanner reading per posture bin. A worse posture means the scanner
# is expected to come back with a higher (more alarming) score.
POSTURE_TO_ZSTAR = {0: 0.85, 1: 0.60, 2: 0.40, 3: 0.20, 4: 0.05}

# --------------------------------------------------------------------------
# Beam sensor model parameters (carried over from Assignment 1)
# --------------------------------------------------------------------------

BEAM_PARAMS = {
    'z_hit': 0.72,
    'sigma_hit': 0.10,
    'lam_short': 4.0,
    'w': (0.72, 0.10, 0.06, 0.12),  # hit, short, max, random
    'z_max': 1.0,
}

# --------------------------------------------------------------------------
# Remediation workflow graph
# --------------------------------------------------------------------------
#
# Nodes are the pipeline stages plus one branch node, 'Remediate', standing
# for a patch-and-rescan detour. The Deploy -> Build edge is a rollback: it
# exists, but it is priced high because pulling a released build back is the
# most expensive recovery available.

REMEDIATE = 'Remediate'
NODES = STAGES + [REMEDIATE]

START_NODE = 'Commit'
GOAL_NODE = 'Monitor'

BASE_EDGES = [
    ('Commit', 'Build', 1.0),
    ('Build', 'Scan', 1.0),
    ('Scan', 'Train', 1.0),        # fast path
    ('Scan', REMEDIATE, 1.5),      # patch-and-rescan detour
    (REMEDIATE, 'Train', 1.0),
    ('Train', 'Validate', 1.0),
    ('Validate', 'Deploy', 1.0),
    ('Deploy', 'Monitor', 1.0),
    ('Deploy', 'Build', 3.0),      # rollback, deliberately expensive
]

# Edge cost = base engineering cost + RISK_SCALE * P(hotspot at destination).
RISK_SCALE = 6.0

# Risk is looked up from the map at a fixed posture row, which acts as the
# planning-time context. Index 2 is the 'Moderate' bin.
POSTURE_CONTEXT = 2

# Flat penalty for the Remediate branch node, which has no stage of its own
# and therefore no row in the risk map.
REMEDIATE_PENALTY = 0.5

# --------------------------------------------------------------------------
# Layout used when publishing the plan as a nav_msgs/Path for RViz
# --------------------------------------------------------------------------
#
# Stages sit on a straight line at the planning-context row so the path draws
# left to right across the risk map. Remediate is offset below the line so the
# detour is visually distinct from the fast path.

NODE_LAYOUT = {name: (float(i), float(POSTURE_CONTEXT)) for i, name in enumerate(STAGES)}
NODE_LAYOUT[REMEDIATE] = (float(STAGE_IDX['Scan']) + 0.5, float(POSTURE_CONTEXT) - 1.5)

# Frame all published geometry lives in. Nothing here needs a real TF tree;
# a single static transform in the launch file is enough for RViz.
MAP_FRAME = 'map'
