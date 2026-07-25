"""Correctness tests for the D* Lite planner.

The reference is a plain Dijkstra implemented locally rather than pulled from
networkx. That keeps the test suite runnable on a lab image with nothing
installed beyond numpy, and it removes any chance of the two implementations
sharing a bug through a shared library.
"""

import heapq

import numpy as np
import pytest

from ampora_planner.ampora_core.config import GOAL_NODE, NODES, N_STAGES, START_NODE
from ampora_planner.ampora_core.dstar_lite import DStarLite, build_cost_graph

INF = float('inf')


def dijkstra(graph, start, goal):
    """Reference shortest path cost."""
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
    planner, _ = solved(build_cost_graph(None))
    assert 'Remediate' not in planner.extract_path()

    planner.update_edge_cost('Scan', 'Train', 9.0)
    planner.compute_shortest_path()

    assert 'Remediate' in planner.extract_path()
    assert planner.path_cost() == pytest.approx(dijkstra(planner.graph, START_NODE, GOAL_NODE))


def test_incremental_replan_touches_fewer_vertices_than_scratch():
    """The locality property that makes D* Lite worth using over Dijkstra."""
    planner, _ = solved(build_cost_graph(None))
    planner.update_edge_cost('Scan', 'Train', 9.0)
    incremental = planner.compute_shortest_path()

    scratch_graph = build_cost_graph(None)
    scratch_graph['Scan']['Train'] = 9.0
    _, from_scratch = solved(scratch_graph)

    assert len(incremental) < len(from_scratch)
    assert len(from_scratch) == len(NODES)


def test_agrees_with_dijkstra_across_random_risk_maps():
    """Randomised agreement, including after an incremental cost change."""
    rng = np.random.RandomState(0)
    for _ in range(200):
        graph = build_cost_graph(rng.rand(N_STAGES))
        planner, _ = solved(graph)
        assert planner.path_cost() == pytest.approx(dijkstra(graph, START_NODE, GOAL_NODE))

        planner.update_edge_cost('Scan', 'Train', float(rng.uniform(0.5, 15.0)))
        planner.compute_shortest_path()
        assert planner.path_cost() == pytest.approx(
            dijkstra(planner.graph, START_NODE, GOAL_NODE))


def test_repeated_replans_do_not_drift():
    """Applying and clearing the same override must return the original cost."""
    graph = build_cost_graph(None)
    planner, _ = solved(graph)
    original = planner.path_cost()
    base_cost = graph['Scan']['Train']

    for _ in range(10):
        planner.update_edge_cost('Scan', 'Train', 9.0)
        planner.compute_shortest_path()
        planner.update_edge_cost('Scan', 'Train', base_cost)
        planner.compute_shortest_path()

    assert planner.path_cost() == pytest.approx(original)


def test_unknown_edge_raises():
    planner, _ = solved(build_cost_graph(None))
    with pytest.raises(KeyError):
        planner.update_edge_cost('Commit', 'Monitor', 1.0)


def test_risk_map_raises_cost_monotonically():
    """A riskier map must never produce a cheaper plan."""
    low, _ = solved(build_cost_graph([0.1] * N_STAGES))
    high, _ = solved(build_cost_graph([0.9] * N_STAGES))
    assert high.path_cost() > low.path_cost()
