"""Shared state-space definition for AMPORA.

AMPORA treats a CI/CD + MLOps pipeline as the environment a mobile robot
navigates. The mapping used throughout Assignment 1 and Assignment 2:

    robot pose (x, y, theta)  ->  (pipeline stage, environment tier, strategy)
    range sensor reading      ->  security scanner probe score z in [0, 1]
    occupancy grid            ->  per-cell probability of a vulnerability hotspot
    obstacle appearing        ->  a CVE firing and spiking an edge cost
    path to goal              ->  cheapest route through the remediation workflow

Every module in ampora_core is plain Python plus numpy. Nothing here imports
rclpy, so the algorithms can be unit tested on any machine, with or without a
ROS2 installation.
"""

# --------------------------------------------------------------------------
# State space
# --------------------------------------------------------------------------

STAGES = ['Commit', 'Build', 'Scan', 'Train', 'Validate', 'Deploy', 'Monitor']
N_STAGES = len(STAGES)

STAGE_IDX = {name: i for i, name in enumerate(STAGES)}

# Expected scanner reading per security-posture level. Security posture is no
# longer a spatial axis of the grid (the second axis is the environment tier -
# see below), so this table no longer indexes any belief state. It is kept as
# the calibration curve the beam sensor model is characterised against: a
# worse posture means the scanner is expected to come back with a higher (more
# alarming) score, and test_sensor_model asserts the likelihood peaks at the
# matching level.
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
# 2D grid: pipeline stage (columns) x deployment environment tier (rows),
# plus a Remediation cell attached to each (stage, env) pair at the stages
# where a patch-and-retry detour makes sense. Remediation is a forward bypass:
# core_node -> remediate_node -> next_stage_node. This allows CVE hedging without
# the need to cross the same spiked edge again.
# --------------------------------------------------------------------------

ENVIRONMENTS = ['Dev', 'Staging', 'Prod']
N_ENV = len(ENVIRONMENTS)
ENV_IDX = {name: i for i, name in enumerate(ENVIRONMENTS)}

# Remediation is a FORWARD bypass (core -> remediate -> next stage), so every
# remediation stage must have a next stage to bypass into. The last stage can
# never appear here - _build_base_edges below indexes STAGES[si + 1] for these
# stages with no bounds guard, and the assert makes that requirement explicit
# rather than leaving it as an IndexError waiting to happen.
REMEDIATION_STAGES = ['Scan', 'Train', 'Validate']
assert STAGES[-1] not in REMEDIATION_STAGES, (
    'the last stage has no next stage to bypass into')


def node_name(stage, env):
    return '{}|{}'.format(stage, env)


def remediate_name(stage, env):
    return 'Remediate|{}|{}'.format(stage, env)


CORE_NODES = [node_name(s, e) for e in ENVIRONMENTS for s in STAGES]
REMEDIATE_NODES = [remediate_name(s, e) for e in ENVIRONMENTS for s in REMEDIATION_STAGES]
NODES = CORE_NODES + REMEDIATE_NODES

# node -> (stage_idx, env_idx). Remediate nodes map to the cell they detour
# from, since that is the (stage, env) their risk/heuristic should use.
NODE_TO_CELL = {}
for e in ENVIRONMENTS:
    for s in STAGES:
        NODE_TO_CELL[node_name(s, e)] = (STAGE_IDX[s], ENV_IDX[e])
for e in ENVIRONMENTS:
    for s in REMEDIATION_STAGES:
        NODE_TO_CELL[remediate_name(s, e)] = (STAGE_IDX[s], ENV_IDX[e])

START_NODE = node_name('Commit', 'Dev')
GOAL_NODE = node_name('Monitor', 'Prod')

# Direction-based engineering costs. Ordering matches the design spec:
# advance is cheapest, remediate-out is equally cheap (you already paid to
# get in), promote costs more than either, remediate-in costs a bit more
# than promote (you are pausing forward progress), rollback is expensive,
# demote is the worst (undoing a promotion).
ADVANCE_COST = 1.0
REMEDIATE_OUT_COST = 1.0
PROMOTE_COST = 2.0
REMEDIATE_IN_COST = 1.5
ROLLBACK_COST = 3.0
DEMOTE_COST = 4.0

MIN_EDGE_COST = min(
    ADVANCE_COST, REMEDIATE_OUT_COST, PROMOTE_COST, REMEDIATE_IN_COST,
    ROLLBACK_COST, DEMOTE_COST,
)


def _build_base_edges():
    edges = []
    for e in ENVIRONMENTS:
        for s in STAGES:
            u = node_name(s, e)
            si, ei = STAGE_IDX[s], ENV_IDX[e]
            if si + 1 < N_STAGES:
                edges.append((u, node_name(STAGES[si + 1], e), ADVANCE_COST))
            if si - 1 >= 0:
                edges.append((u, node_name(STAGES[si - 1], e), ROLLBACK_COST))
            if ei + 1 < N_ENV:
                edges.append((u, node_name(s, ENVIRONMENTS[ei + 1]), PROMOTE_COST))
            if ei - 1 >= 0:
                edges.append((u, node_name(s, ENVIRONMENTS[ei - 1]), DEMOTE_COST))
            if s in REMEDIATION_STAGES:
                r = remediate_name(s, e)
                edges.append((u, r, REMEDIATE_IN_COST))
                edges.append((r, node_name(STAGES[si + 1], e), REMEDIATE_OUT_COST))
    return edges


BASE_EDGES = _build_base_edges()

RISK_SCALE = 6.0
REMEDIATE_PENALTY = 0.5


def heuristic(a, b):
    """Admissible Manhattan-distance estimate between any two grid nodes.

    Compensates for entering a Remediate node (b), which costs an extra hop
    to the remediate cell before continuing toward b. Exiting a Remediate node
    (a) is now a normal forward hop at MIN_EDGE_COST, so no extra compensation
    is needed. Thus the compensation is asymmetric: +1 hop only for destination.

    Not claimed to be consistent (direction costs are asymmetric), only
    admissible, which is what D* Lite's correctness actually needs.
    """
    if a == b:
        return 0.0
    (sa, ea), (sb, eb) = NODE_TO_CELL[a], NODE_TO_CELL[b]
    dist = abs(sa - sb) + abs(ea - eb)
    if b in REMEDIATE_NODES:
        dist += 1
    return dist * MIN_EDGE_COST


# Layout for RViz / notebook plotting: x = stage index, y = env index.
# Remediate cells sit half a row below their origin cell.
NODE_LAYOUT = {}
for e in ENVIRONMENTS:
    for s in STAGES:
        NODE_LAYOUT[node_name(s, e)] = (float(STAGE_IDX[s]), float(ENV_IDX[e]))
for e in ENVIRONMENTS:
    for s in REMEDIATION_STAGES:
        NODE_LAYOUT[remediate_name(s, e)] = (float(STAGE_IDX[s]), float(ENV_IDX[e]) - 0.5)

# Latent posture baseline per cell: environments closer to Prod are treated
# as inherently higher-scrutiny (worse expected reading baseline) since a
# vulnerability there matters more - posture is no longer a spatial axis,
# but still needs to drive the scanner's expected reading per cell.
CELL_TO_ZSTAR = {}
for e in ENVIRONMENTS:
    env_bias = {'Dev': 0.20, 'Staging': 0.35, 'Prod': 0.50}[e]
    for s in STAGES:
        CELL_TO_ZSTAR[(STAGE_IDX[s], ENV_IDX[e])] = env_bias

# Frame all published geometry lives in. Nothing here needs a real TF tree;
# a single static transform in the launch file is enough for RViz.
MAP_FRAME = 'map'
