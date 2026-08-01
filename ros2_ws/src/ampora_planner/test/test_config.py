"""Tests for the 2D stage x environment grid construction."""

from ampora_planner.ampora_core.config import (
    BASE_EDGES, ENVIRONMENTS, GOAL_NODE, MIN_EDGE_COST, N_ENV, N_STAGES,
    NODES, NODE_TO_CELL, REMEDIATE_NODES, START_NODE, STAGE_IDX, STAGES, heuristic,
    node_name, remediate_name,
)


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


def test_heuristic_is_symmetric_in_hop_count():
    a, b = node_name('Commit', 'Dev'), node_name('Monitor', 'Prod')
    assert heuristic(a, b) == heuristic(b, a)


def test_heuristic_is_zero_for_remediate_node_against_itself():
    r = remediate_name('Scan', 'Dev')
    assert heuristic(r, r) == 0.0
