"""D* Lite remediation planner node (Assignment 2, Part B-C).

    in   /ampora/risk_map         nav_msgs/OccupancyGrid
    in   /ampora/vuln_events      std_msgs/String (JSON)
    out  /ampora/remediation_path nav_msgs/Path
    out  /ampora/planner_status   std_msgs/String (JSON)

The node holds one long lived D* Lite search. It is never rebuilt from scratch:
both a map update and a CVE event are applied as edge cost changes, and the
search repairs only the vertices those changes actually affect. The number of
vertices touched is published on every replan so the incremental saving can be
read straight off the topic rather than asserted.

Cost precedence: an active CVE override wins over the map derived cost for that
edge. Clearing the override returns the edge to whatever the current map says.
"""

import json

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from ..ampora_core.config import GOAL_NODE, MAP_FRAME, NODE_LAYOUT, NODES, N_ENV, N_STAGES, START_NODE
from ..ampora_core.dstar_lite import DStarLite, build_cost_graph

LATCHED = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


class DStarPlannerNode(Node):

    def __init__(self):
        super().__init__('dstar_planner')

        # Overrides keyed by (from, to). Populated by CVE events.
        self.overrides = {}
        self.cell_risk = None
        self.last_good_path = []

        # Start from the uninformative prior so the node is useful even if the
        # mapping node is not running.
        graph = build_cost_graph(None)
        self.planner = DStarLite(graph, START_NODE, GOAL_NODE)
        touched = self.planner.compute_shortest_path()

        self.path_pub = self.create_publisher(Path, '/ampora/remediation_path', LATCHED)
        self.status_pub = self.create_publisher(String, '/ampora/planner_status', LATCHED)

        self.create_subscription(OccupancyGrid, '/ampora/risk_map', self.on_map, LATCHED)
        self.create_subscription(String, '/ampora/vuln_events', self.on_vuln_event, 10)

        self.get_logger().info('dstar_planner up: {} nodes, goal={}'.format(len(NODES), GOAL_NODE))
        self.publish_plan(touched, trigger='startup')

    # -- inputs ------------------------------------------------------------

    def on_map(self, msg):
        """Fold a new risk map in as a set of edge cost changes."""
        if msg.info.width != N_STAGES or msg.info.height != N_ENV:
            self.get_logger().warn(
                'risk map {}x{} does not match {}x{} grid, ignoring'.format(
                    msg.info.width, msg.info.height, N_STAGES, N_ENV))
            return

        # Row-major, x (stage) fastest, matching grid_mapper's publish_map.
        grid = [
            [max(0, msg.data[ei * N_STAGES + si]) / 100.0 for ei in range(N_ENV)]
            for si in range(N_STAGES)
        ]
        self.cell_risk = grid

        touched = self.apply_costs()
        if touched is not None:
            self.publish_plan(touched, trigger='risk_map_update')

    def on_vuln_event(self, msg):
        """Apply or clear a CVE cost override on one edge."""
        try:
            event = json.loads(msg.data)
            edge = tuple(event['edge'])
            cost = event.get('cost')
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().error('malformed vuln event {!r}: {}'.format(msg.data, exc))
            return

        if edge[0] not in self.planner.graph or edge[1] not in self.planner.graph.get(edge[0], {}):
            self.get_logger().error(
                'vuln event names unknown edge {} -> {}, ignoring'.format(edge[0], edge[1]))
            return

        if cost is None:
            self.overrides.pop(edge, None)
            self.get_logger().info('cleared override on {} -> {}'.format(edge[0], edge[1]))
        else:
            self.overrides[edge] = float(cost)
            self.get_logger().warn(
                '{} raises {} -> {} to {}'.format(
                    event.get('cve', 'event'), edge[0], edge[1], cost))

        touched = self.apply_costs()
        if touched is not None:
            self.publish_plan(touched, trigger='vuln_event')

    # -- planning ----------------------------------------------------------

    def apply_costs(self):
        """Reconcile the live graph with map plus overrides, then repair.

        Only edges whose cost actually moved are handed to the planner, so the
        vertices touched count reflects genuine incremental work.
        """
        target = build_cost_graph(self.cell_risk)
        for (u, v), cost in self.overrides.items():
            if u in target and v in target[u]:
                target[u][v] = cost

        changed = 0
        for u, neighbours in target.items():
            for v, cost in neighbours.items():
                if abs(self.planner.graph[u][v] - cost) > 1e-9:
                    self.planner.update_edge_cost(u, v, cost)
                    changed += 1

        if changed == 0:
            return None
        return self.planner.compute_shortest_path()

    # -- outputs -----------------------------------------------------------

    def publish_plan(self, touched, trigger):
        path_nodes = self.planner.extract_path()
        cost = self.planner.path_cost()

        if not path_nodes:
            self.get_logger().error(
                'no route from {} to {}, holding last known good plan'.format(
                    START_NODE, GOAL_NODE))
            path_nodes = self.last_good_path
        else:
            self.last_good_path = path_nodes

        self.path_pub.publish(self._path_msg(path_nodes))

        status = {
            'trigger': trigger,
            'path': path_nodes,
            'cost': None if cost == float('inf') else round(float(cost), 4),
            'vertices_touched': sorted(touched),
            'vertices_touched_count': len(touched),
            'vertices_total': len(NODES),
            'active_overrides': {'{}->{}'.format(u, v): c for (u, v), c in self.overrides.items()},
        }
        self.status_pub.publish(String(data=json.dumps(status)))

        self.get_logger().info(
            '[{}] path={} cost={} touched {}/{} vertices'.format(
                trigger,
                ' -> '.join(path_nodes) if path_nodes else '(none)',
                status['cost'],
                len(touched),
                len(NODES)))

    @staticmethod
    def _path_msg(path_nodes):
        msg = Path()
        msg.header.frame_id = MAP_FRAME
        for name in path_nodes:
            x, y = NODE_LAYOUT[name]
            pose = PoseStamped()
            pose.header.frame_id = MAP_FRAME
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = DStarPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
