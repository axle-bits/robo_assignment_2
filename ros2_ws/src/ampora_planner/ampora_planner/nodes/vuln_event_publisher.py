"""Vulnerability event publisher: the dynamic obstacle source.

    out  /ampora/vuln_events  std_msgs/String  (JSON payload)

A CVE firing on a pipeline edge is the AMPORA equivalent of an obstacle
appearing in front of a robot: an edge that used to be cheap suddenly is not,
and the planner has to react without rebuilding its whole search.

The node alternates between raising and clearing the cost on the fast path so a
running demo shows the planner divert onto the Remediate branch and then come
back, which is what makes the replanning visible in RViz.

The CVE is modelled as a shared-dependency vulnerability and fires on the same
stage transition in *every* environment tier at once. Spiking a single lane
(say `Scan|Dev -> Train|Dev`) does not force a detour on this grid: the planner
simply promotes to `Staging` or `Prod` first and crosses the un-spiked copy of
the same edge there, so the plotted route never changes and the demo shows
nothing. Spiking all three lanes is both more realistic for a CVE in a shared
dependency and the scenario the planner tests exercise
(`test_cost_spike_diverts_onto_remediate_branch`).

Payload format, one message per affected edge:

    {"edge": ["Scan|Dev", "Train|Dev"], "cost": 9.0,  "cve": "CVE-2026-1337"}
    {"edge": ["Scan|Dev", "Train|Dev"], "cost": null, "cve": null}

A null cost clears the override and returns the edge to its map derived cost.
"""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from ..ampora_core.config import ENVIRONMENTS, node_name


class VulnEventPublisher(Node):

    def __init__(self):
        super().__init__('vuln_event_publisher')

        self.declare_parameter('period', 8.0)
        self.declare_parameter('stage_from', 'Scan')
        self.declare_parameter('stage_to', 'Train')
        self.declare_parameter('spike_cost', 9.0)
        self.declare_parameter('cve_id', 'CVE-2026-1337')

        period = self.get_parameter('period').value
        self.stage_from = self.get_parameter('stage_from').value
        self.stage_to = self.get_parameter('stage_to').value
        self.spike_cost = float(self.get_parameter('spike_cost').value)
        self.cve_id = self.get_parameter('cve_id').value

        # One edge per environment tier: the same stage transition in Dev,
        # Staging and Prod. Published back to back in a single timer tick so
        # the planner sees them as one logical event.
        self.edges = [
            [node_name(self.stage_from, env), node_name(self.stage_to, env)]
            for env in ENVIRONMENTS
        ]

        self.active = False
        self.pub = self.create_publisher(String, '/ampora/vuln_events', 10)
        self.create_timer(period, self.on_timer)

        self.get_logger().info(
            'vuln_event_publisher up: toggling {} -> {} in all {} environments '
            '({}) every {}s'.format(
                self.stage_from, self.stage_to, len(ENVIRONMENTS),
                ', '.join(ENVIRONMENTS), period))

    def on_timer(self):
        self.active = not self.active

        if self.active:
            self.get_logger().warn(
                '{} detected in a shared dependency: {} -> {} raised to {} in '
                'all {} environments'.format(
                    self.cve_id, self.stage_from, self.stage_to,
                    self.spike_cost, len(ENVIRONMENTS)))
        else:
            self.get_logger().info(
                'patch verified: {} -> {} overrides cleared in all {} '
                'environments'.format(
                    self.stage_from, self.stage_to, len(ENVIRONMENTS)))

        for edge in self.edges:
            if self.active:
                payload = {'edge': edge, 'cost': self.spike_cost, 'cve': self.cve_id}
            else:
                payload = {'edge': edge, 'cost': None, 'cve': None}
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
