"""D* Lite over the AMPORA remediation workflow (Assignment 2, Part B-C).

This is the textbook D* Lite of Koenig and Likhachev, including the key
modifier k_m and the priority queue termination test, so replanning after the
start has advanced stays correct without reinitialising the search.

On the heuristic. D* Lite is normally run with an admissible h(start, s). The
pipeline stages here have no metric embedding, so there is no distance between
'Scan' and 'Deploy' that could act as an admissible estimate. h = 0 is the
honest choice rather than an invented one. That is a legitimate degenerate
case: with a zero heuristic the algorithm reduces to incremental Dijkstra, and
it keeps the property the planner is actually being used for, which is that a
cost change only forces re-expansion of the vertices it actually affects.

The edge costs come from the risk map published by the mapping node, so a
vulnerability observed during the run reshapes the plan on the next update.
"""

import heapq
import itertools

from .config import (
    BASE_EDGES,
    NODES,
    REMEDIATE_PENALTY,
    RISK_SCALE,
    STAGE_IDX,
)

INF = float('inf')


def build_cost_graph(stage_risk):
    """Build the workflow graph with risk weighted edge costs.

    Cost of an edge is the base engineering cost plus a penalty proportional to
    the probability that the destination stage is a vulnerability hotspot.

    Args:
        stage_risk: sequence of per stage hotspot probabilities, indexed the
            same way as config.STAGES. Pass None for an unmapped world, in
            which case every stage takes the uninformative 0.5 prior.
    """
    if stage_risk is None:
        stage_risk = [0.5] * len(STAGE_IDX)

    def penalty(node):
        if node not in STAGE_IDX:
            return REMEDIATE_PENALTY
        return RISK_SCALE * float(stage_risk[STAGE_IDX[node]])

    graph = {n: {} for n in NODES}
    for u, v, base in BASE_EDGES:
        graph[u][v] = base + penalty(v)
    return graph


def reverse_graph(graph):
    """Predecessor view of the graph, needed for the backward search."""
    rev = {n: {} for n in graph}
    for u, neighbours in graph.items():
        for v, cost in neighbours.items():
            rev[v][u] = cost
    return rev


class DStarLite:
    """Incremental shortest path search from start to goal with h = 0."""

    def __init__(self, graph, start, goal):
        self.graph = graph
        self.preds = reverse_graph(graph)
        self.start = start
        self.goal = goal

        self.g = {n: INF for n in graph}
        self.rhs = {n: INF for n in graph}
        self.rhs[goal] = 0.0

        self.k_m = 0.0
        self.queue = []
        self.queue_keys = {}
        self._counter = itertools.count()

        self._insert(goal)

    # -- priority queue helpers -------------------------------------------
    #
    # Python's heapq has no decrease-key, so entries are left in place and
    # marked stale via queue_keys. A popped entry whose key no longer matches
    # the authoritative one is discarded.

    def calc_key(self, u):
        m = min(self.g[u], self.rhs[u])
        # h(start, u) is identically zero, so it drops out of the first term.
        return (m + self.k_m, m)

    def _insert(self, u):
        key = self.calc_key(u)
        self.queue_keys[u] = key
        heapq.heappush(self.queue, (key, next(self._counter), u))

    def _remove(self, u):
        self.queue_keys.pop(u, None)

    def _top(self):
        """Peek the cheapest live entry, dropping stale ones."""
        while self.queue:
            key, _, u = self.queue[0]
            if self.queue_keys.get(u) != key:
                heapq.heappop(self.queue)
                continue
            return key, u
        return None, None

    def update_vertex(self, u):
        if u != self.goal:
            succs = self.graph.get(u, {})
            self.rhs[u] = min(
                (cost + self.g[v] for v, cost in succs.items()),
                default=INF,
            )
        self._remove(u)
        if self.g[u] != self.rhs[u]:
            self._insert(u)

    def compute_shortest_path(self, max_iterations=10000):
        """Run the search to consistency.

        Returns the set of vertices whose g value actually changed. That is the
        meaningful measure of replanning work: raw queue pop counts overstate
        it, because many pops are stale entries or no-op consistency checks.
        """
        touched = set()
        iterations = 0

        while iterations < max_iterations:
            key, u = self._top()
            if u is None:
                break
            # Termination test must use inequality, not "rhs > g". Before the
            # start is first reached g[start] is infinite while rhs[start] is
            # already finite, and "finite > inf" is false, which would stop the
            # search one step early and leave the start unreachable.
            start_consistent = self.rhs[self.start] == self.g[self.start]
            if start_consistent and not key < self.calc_key(self.start):
                break

            iterations += 1
            heapq.heappop(self.queue)
            k_new = self.calc_key(u)

            if key < k_new:
                # Key was raised while the entry sat in the queue: reinsert.
                self.queue_keys[u] = k_new
                heapq.heappush(self.queue, (k_new, next(self._counter), u))
            elif self.g[u] > self.rhs[u]:
                # Overconsistent: accept the improved cost.
                self.g[u] = self.rhs[u]
                self._remove(u)
                touched.add(u)
                for p in self.preds.get(u, {}):
                    self.update_vertex(p)
            else:
                # Underconsistent: invalidate and let the predecessors resettle.
                self.g[u] = INF
                touched.add(u)
                self.update_vertex(u)
                for p in self.preds.get(u, {}):
                    self.update_vertex(p)

        return touched

    def update_edge_cost(self, u, v, new_cost):
        """Apply a cost change on edge u -> v and repair the affected vertices."""
        if u not in self.graph or v not in self.graph.get(u, {}):
            raise KeyError('no edge {} -> {}'.format(u, v))
        self.graph[u][v] = new_cost
        self.preds[v][u] = new_cost
        self.update_vertex(u)

    def set_start(self, new_start):
        """Advance the start vertex as the pipeline executes.

        The key modifier absorbs the cost already travelled, which is the whole
        reason D* Lite can keep its search tree across moves instead of
        restarting like plain LPA*. With h = 0 the increment is zero, but the
        hook is kept so the node stays correct if a heuristic is ever added.
        """
        self.k_m += 0.0
        self.start = new_start

    def extract_path(self, start=None, max_length=64):
        """Greedily follow the cheapest successor from start to goal."""
        current = self.start if start is None else start
        if self.g.get(current, INF) == INF:
            return []

        path = [current]
        visited = {current}
        while current != self.goal and len(path) < max_length:
            succs = self.graph.get(current, {})
            if not succs:
                return []
            current = min(succs, key=lambda v: succs[v] + self.g[v])
            if current in visited:
                # Should not happen with consistent g values, but a cycle here
                # would hang the node, so bail out rather than spin.
                return []
            visited.add(current)
            path.append(current)

        return path if path[-1] == self.goal else []

    def path_cost(self):
        """Cost of the current best path from start to goal."""
        return self.g[self.start]
