"""Vulnerability event publisher: the dynamic obstacle source.

    out  /ampora/vuln_events  std_msgs/String  (JSON payload)

A CVE firing on a pipeline edge is the AMPORA equivalent of an obstacle
appearing in front of a robot: an edge that used to be cheap suddenly is not,
and the planner has to react without rebuilding its whole search.

The node alternates between raising and clearing the cost on the fast path so a
running demo shows the planner divert onto the Remediate branch and then come
back, which is what makes the replanning visible in RViz.

Payload format:

    {"edge": ["Scan", "Train"], "cost": 9.0,  "cve": "CVE-2026-1337"}
    {"edge": ["Scan", "Train"], "cost": null, "cve": null}

A null cost clears the override and returns the edge to its map derived cost.
"""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class VulnEventPublisher(Node):

    def __init__(self):
        super().__init__('vuln_event_publisher')

        self.declare_parameter('period', 8.0)
        self.declare_parameter('edge_from', 'Scan|Dev')
        self.declare_parameter('edge_to', 'Train|Dev')
        self.declare_parameter('spike_cost', 9.0)
        self.declare_parameter('cve_id', 'CVE-2026-1337')

        period = self.get_parameter('period').value
        self.edge = [
            self.get_parameter('edge_from').value,
            self.get_parameter('edge_to').value,
        ]
        self.spike_cost = float(self.get_parameter('spike_cost').value)
        self.cve_id = self.get_parameter('cve_id').value

        self.active = False
        self.pub = self.create_publisher(String, '/ampora/vuln_events', 10)
        self.create_timer(period, self.on_timer)

        self.get_logger().info(
            'vuln_event_publisher up: toggling {} -> {} every {}s'.format(
                self.edge[0], self.edge[1], period))

    def on_timer(self):
        self.active = not self.active

        if self.active:
            payload = {'edge': self.edge, 'cost': self.spike_cost, 'cve': self.cve_id}
            self.get_logger().warn(
                '{} detected on {} -> {}, cost raised to {}'.format(
                    self.cve_id, self.edge[0], self.edge[1], self.spike_cost))
        else:
            payload = {'edge': self.edge, 'cost': None, 'cve': None}
            self.get_logger().info(
                'patch verified on {} -> {}, cost override cleared'.format(
                    self.edge[0], self.edge[1]))

        self.pub.publish(String(data=json.dumps(payload)))


def main(args=None):
    rclpy.init(args=args)
    node = VulnEventPublisher()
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
