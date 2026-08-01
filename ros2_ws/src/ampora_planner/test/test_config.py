"""Tests for the 2D stage x environment grid construction."""

import heapq

import numpy as np

from ampora_planner.ampora_core.config import (
    BASE_EDGES, ENVIRONMENTS, GOAL_NODE, MIN_EDGE_COST, N_ENV, N_STAGES,
    NODES, NODE_TO_CELL, REMEDIATE_NODES, START_NODE, STAGE_IDX, STAGES, heuristic,
    node_name, remediate_name,
)
from ampora_planner.ampora_core.dstar_lite import build_cost_graph

INF = float('inf')


def dijkstra_from(graph, source):
    """True shortest cost from source to every reachable node.

    Same algorithm as test_dstar_lite.dijkstra, but returning the whole
    distance table in one sweep so an all-pairs check stays O(V) Dijkstra runs
    rather than O(V^2) single-target ones.
    """
    dist = {n: INF for n in graph}
    dist[source] = 0.0
    queue = [(0.0, source)]
    visited = set()
    while queue:
        d, u = heapq.heappop(queue)
        if u in visited:
            continue
        visited.add(u)
        for v, cost in graph[u].items():
            if d + cost < dist[v]:
                dist[v] = d + cost
                heapq.heappush(queue, (dist[v], v))
    return dist


def test_node_count_is_30():
    assert len(NODES) == N_STAGES * N_ENV + len(REMEDIATE_NODES)
    assert len(NODES) == 30


def test_start_and_goal_are_valid_nodes():
    assert START_NODE in NODES
    assert GOAL_NODE in NODES
    assert START_NODE == node_name('Commit', 'Dev')
    assert GOAL_NODE == node_name('Monitor', 'Prod')


def test_every_node_has_a_cell():
    for n in NODES:
        assert n in NODE_TO_CELL
        si, ei = NODE_TO_CELL[n]
        assert 0 <= si < N_STAGES
        assert 0 <= ei < N_ENV


def test_remediation_edges_lead_forward_to_next_stage():
    """Remediate nodes are forward bypasses: core -> remediate -> next_stage."""
    graph = {n: {} for n in NODES}
    for u, v, cost in BASE_EDGES:
        graph[u][v] = cost
    for r in REMEDIATE_NODES:
        # r is remediate_name(stage, env); find its one inbound edge (origin)
        # and confirm its one outbound edge lands on the NEXT stage, same env.
        origin_edges = [(u, v) for u, v, _ in BASE_EDGES if v == r]
        assert len(origin_edges) == 1
        origin = origin_edges[0][0]
        assert r in graph[origin]
        outbound = list(graph[r].keys())
        assert len(outbound) == 1
        # Extract stage and env from remediate_name format: 'Remediate|Stage|Env'
        parts = r.split('|')
        stage = parts[1]
        env = parts[2]
        next_stage = STAGES[STAGE_IDX[stage] + 1]
        assert outbound[0] == node_name(next_stage, env)


def test_heuristic_is_zero_at_goal():
    assert heuristic(GOAL_NODE, GOAL_NODE) == 0.0


def test_heuristic_is_admissible_lower_bound_on_direct_hops():
    # Manhattan distance times the cheapest possible per-hop cost can never
    # exceed the true cheapest cost between two adjacent-ish nodes.
    a = node_name('Commit', 'Dev')
    b = node_name('Build', 'Dev')
    assert heuristic(a, b) <= 1.0 * MIN_EDGE_COST + 1e-9


def test_heuristic_exiting_remediate_is_single_forward_hop():
    """After forward-bypass fix, exiting a Remediate node is a normal single
    hop at REMEDIATE_OUT_COST == MIN_EDGE_COST == 1.0, so no extra hop
    compensation. heuristic(Remediate|Scan|Dev, Train|Dev) should be just
    the Manhattan distance with no +1 for the Remediate source."""
    from ampora_planner.ampora_core.config import REMEDIATE_OUT_COST
    rem_scan_dev = remediate_name('Scan', 'Dev')
    train_dev = node_name('Train', 'Dev')
    h = heuristic(rem_scan_dev, train_dev)
    # Distance is |2-3| + |0-0| = 1 stage difference, no extra hop
    # h = 1 * MIN_EDGE_COST = 1.0
    # True minimum cost is REMEDIATE_OUT_COST + risk(Train|Dev), risk >= 0
    # REMEDIATE_OUT_COST = MIN_EDGE_COST = 1.0, so h should not exceed 1.0
    assert h <= REMEDIATE_OUT_COST + 1e-9


def test_heuristic_entering_remediate_includes_extra_hop():
    """Entering a Remediate node costs an extra hop before continuing, so
    the +1 compensation on destination (b) remains valid and necessary for
    admissibility. heuristic(Scan|Dev, Remediate|Scan|Dev) should include +1."""
    from ampora_planner.ampora_core.config import REMEDIATE_IN_COST
    scan_dev = node_name('Scan', 'Dev')
    rem_scan_dev = remediate_name('Scan', 'Dev')
    h = heuristic(scan_dev, rem_scan_dev)
    # Distance is |2-2| + |0-0| = 0 stages, plus +1 for the Remediate
    # destination, so h = (0 + 1) * MIN_EDGE_COST = 1.0. The only edge into
    # Remediate|Scan|Dev costs REMEDIATE_IN_COST (1.5) plus a non-negative
    # risk penalty, so h stays below the true cost and remains admissible.
    assert h <= REMEDIATE_IN_COST + 1e-9


def test_heuristic_is_symmetric_in_hop_count():
    a, b = node_name('Commit', 'Dev'), node_name('Monitor', 'Prod')
    assert heuristic(a, b) == heuristic(b, a)


def test_heuristic_is_zero_for_remediate_node_against_itself():
    r = remediate_name('Scan', 'Dev')
    assert heuristic(r, r) == 0.0


def test_heuristic_is_admissible_for_every_node_pair_across_random_risk_maps():
    """The central correctness claim of the heuristic: h(a, b) never exceeds
    the true cheapest cost from a to b, for EVERY ordered pair of the 30
    nodes, on the uniform prior and on several random risk maps.

    Admissibility is what D* Lite's correctness proof needs, and it is
    sensitive to both the risk scale (which only ever *raises* real edge
    costs, so it cannot break admissibility on its own) and to the Remediate
    detour compensation (which can, and did, break it during development).
    Checking every pair rather than a couple of hand-picked ones is the point:
    the two admissibility regressions that occurred on this grid were both at
    Remediate nodes, not on the core lattice.
    """
    rng = np.random.RandomState(0)
    risk_maps = [None] + [rng.rand(N_STAGES, N_ENV) for _ in range(5)]

    for risk_map in risk_maps:
        graph = build_cost_graph(risk_map)
        for a in NODES:
            true_cost = dijkstra_from(graph, a)
            for b in NODES:
                if true_cost[b] == INF:
                    continue  # unreachable: any finite h is vacuously a bound
                assert heuristic(a, b) <= true_cost[b] + 1e-9, (
                    'heuristic({}, {}) = {} exceeds true cost {}'.format(
                        a, b, heuristic(a, b), true_cost[b]))


def test_heuristic_is_nonzero_for_most_distinct_node_pairs():
    """Guards the all-pairs admissibility test above from passing trivially:
    an identically-zero heuristic would satisfy it. Most distinct pairs must
    carry a strictly positive estimate. Pairs sharing a cell (a core node and
    its own Remediate node in the reverse direction) legitimately give 0.
    """
    positive = sum(
        1 for a in NODES for b in NODES if a != b and heuristic(a, b) > 0.0)
    total = sum(1 for a in NODES for b in NODES if a != b)
    assert positive > 0.9 * total
