"""Correctness tests for the D* Lite planner over the stage x environment grid."""

import heapq

import numpy as np
import pytest

from ampora_planner.ampora_core.config import (
    ENVIRONMENTS, GOAL_NODE, MIN_EDGE_COST, NODES, N_ENV, N_STAGES, REMEDIATE_NODES,
    START_NODE, node_name, remediate_name,
)
from ampora_planner.ampora_core.dstar_lite import DStarLite, build_cost_graph

INF = float('inf')


def dijkstra(graph, start, goal):
    dist = {n: INF for n in graph}
    dist[start] = 0.0
    queue = [(0.0, start)]
    visited = set()
    while queue:
        d, u = heapq.heappop(queue)
        if u in visited:
            continue
        visited.add(u)
        if u == goal:
            return d
        for v, cost in graph[u].items():
            if d + cost < dist[v]:
                dist[v] = d + cost
                heapq.heappush(queue, (dist[v], v))
    return dist[goal]


def solved(graph):
    planner = DStarLite(graph, START_NODE, GOAL_NODE)
    touched = planner.compute_shortest_path()
    return planner, touched


def test_matches_dijkstra_on_uniform_prior():
    graph = build_cost_graph(None)
    planner, _ = solved(graph)
    assert planner.path_cost() == pytest.approx(dijkstra(graph, START_NODE, GOAL_NODE))


def test_path_is_valid_and_reaches_goal():
    planner, _ = solved(build_cost_graph(None))
    path = planner.extract_path()
    assert path[0] == START_NODE
    assert path[-1] == GOAL_NODE
    for u, v in zip(path[:-1], path[1:]):
        assert v in planner.graph[u], '{} -> {} is not an edge'.format(u, v)
    assert len(set(path)) == len(path), 'path revisits a node'


def test_path_cost_equals_sum_of_traversed_edges():
    planner, _ = solved(build_cost_graph(None))
    path = planner.extract_path()
    total = sum(planner.graph[u][v] for u, v in zip(path[:-1], path[1:]))
    assert total == pytest.approx(planner.path_cost())


def test_cost_spike_diverts_onto_remediate_branch():
    """A CVE in a shared dependency spikes Scan->Train in every environment
    (not just Dev) - a realistic shared-dependency vulnerability, and the
    scenario that actually forces a Remediate detour on this grid (a
    single-lane spike is bypassable by promoting to another lane first,
    since direction costs don't depend on when you take them)."""
    planner, _ = solved(build_cost_graph(None))
    assert remediate_name('Scan', 'Dev') not in planner.extract_path()

    for env in ENVIRONMENTS:
        planner.update_edge_cost(node_name('Scan', env), node_name('Train', env), 9.0)
    planner.compute_shortest_path()

    path = planner.extract_path()
    assert any(n.startswith('Remediate|Scan|') for n in path)
    assert planner.path_cost() == pytest.approx(dijkstra(planner.graph, START_NODE, GOAL_NODE))


def test_incremental_replan_touches_fewer_vertices_than_scratch():
    scan_dev, train_dev = node_name('Scan', 'Dev'), node_name('Train', 'Dev')
    planner, _ = solved(build_cost_graph(None))
    planner.update_edge_cost(scan_dev, train_dev, 9.0)
    incremental = planner.compute_shortest_path()

    scratch_graph = build_cost_graph(None)
    scratch_graph[scan_dev][train_dev] = 9.0
    _, from_scratch = solved(scratch_graph)

    assert len(incremental) < len(from_scratch)


def test_agrees_with_dijkstra_across_random_risk_maps():
    rng = np.random.RandomState(0)
    scan_dev, train_dev = node_name('Scan', 'Dev'), node_name('Train', 'Dev')
    for _ in range(200):
        graph = build_cost_graph(rng.rand(N_STAGES, N_ENV))
        planner, _ = solved(graph)
        assert planner.path_cost() == pytest.approx(dijkstra(graph, START_NODE, GOAL_NODE))

        planner.update_edge_cost(scan_dev, train_dev, float(rng.uniform(0.5, 15.0)))
        planner.compute_shortest_path()
        assert planner.path_cost() == pytest.approx(
            dijkstra(planner.graph, START_NODE, GOAL_NODE))


def test_repeated_replans_do_not_drift():
    scan_dev, train_dev = node_name('Scan', 'Dev'), node_name('Train', 'Dev')
    graph = build_cost_graph(None)
    planner, _ = solved(graph)
    original = planner.path_cost()
    base_cost = graph[scan_dev][train_dev]

    for _ in range(10):
        planner.update_edge_cost(scan_dev, train_dev, 9.0)
        planner.compute_shortest_path()
        planner.update_edge_cost(scan_dev, train_dev, base_cost)
        planner.compute_shortest_path()

    assert planner.path_cost() == pytest.approx(original)


def test_unknown_edge_raises():
    planner, _ = solved(build_cost_graph(None))
    with pytest.raises(KeyError):
        planner.update_edge_cost('Commit|Dev', 'Monitor|Prod', 1.0)


def test_risk_map_raises_cost_monotonically():
    low, _ = solved(build_cost_graph(np.full((N_STAGES, N_ENV), 0.1)))
    high, _ = solved(build_cost_graph(np.full((N_STAGES, N_ENV), 0.9)))
    assert high.path_cost() > low.path_cost()


def test_heuristic_does_not_increase_pops_and_agrees_with_zero_heuristic():
    """The Manhattan heuristic is admissible and genuinely applied (verified
    non-zero for non-adjacent nodes), but on this graph's scale it provides
    no measurable pop-count reduction versus h=0: MIN_EDGE_COST (1.0) is the
    tightest per-hop estimate that stays admissible (a cell's risk penalty
    can legitimately be 0), while real edge costs after risk penalties run
    4.0-7.0 - a 4-7x looser bound than reality, too loose to prune anything
    on a graph this small and densely connected. This is reported as an
    honest finding rather than forced into a false "speed-up" claim -
    matches the project's existing pattern of reporting honest negative
    results (see Part F, RL localizer vs Bayes filter)."""
    import ampora_planner.ampora_core.dstar_lite as dstar_lite_module

    graph_a = build_cost_graph(None)
    planner_with_h, _ = solved(graph_a)
    pops_with_h = planner_with_h.pops

    original_heuristic = dstar_lite_module.heuristic
    dstar_lite_module.heuristic = lambda a, b: 0.0
    try:
        graph_b = build_cost_graph(None)
        planner_zero_h, _ = solved(graph_b)
        pops_zero_h = planner_zero_h.pops
    finally:
        dstar_lite_module.heuristic = original_heuristic

    assert pops_with_h <= pops_zero_h
    assert planner_with_h.path_cost() == pytest.approx(planner_zero_h.path_cost())


def test_heuristic_is_nonzero_for_distant_nodes():
    """Confirms the heuristic is actually being applied (not silently a
    no-op) even though it doesn't reduce pops - see the test above."""
    from ampora_planner.ampora_core.config import heuristic
    far = node_name('Monitor', 'Dev')
    assert heuristic(START_NODE, far) > 0.0
