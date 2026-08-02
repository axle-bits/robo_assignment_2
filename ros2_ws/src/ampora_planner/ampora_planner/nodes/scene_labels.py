"""Scene annotation for RViz.

    in   /ampora/planner_status  std_msgs/String (JSON)
    out  /ampora/scene_labels    visualization_msgs/MarkerArray

Without this node the RViz scene is a grid of coloured cells, a line and two
spheres, with nothing to say what any axis means. This node turns the state
space into readable text: stage names along the bottom, environment tiers down
the left, the Remediate branch marked in place, and a live readout of the
current plan cost and how many vertices the last replan touched.

All visualization concerns live here. The estimation and planning nodes publish
data only, and none of them depend on this node running.
"""

import json

import rclpy
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from ..ampora_core.config import (
    ENVIRONMENTS, MAP_FRAME, NODE_LAYOUT, REMEDIATE_NODES, STAGES,
)

LATCHED = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

# Marker id ranges, kept apart so updating one group never clobbers another.
# Each group that is emitted as a loop gets a reserved block of 100 ids, which
# is comfortably more than the 7 stages / 3 environments / 9 Remediate nodes
# the grid actually has. The singleton markers live in their own blocks above
# every loop range: with 9 Remediate nodes the loop occupies 200-208, so the
# title and status markers must not sit at 201/202 or the loop's later
# iterations get silently overwritten by them.
ID_STAGE = 0            # + 0..6   (7 stages)
ID_ENVIRONMENT = 100    # + 0..2   (3 environment tiers)
ID_REMEDIATE = 200      # + 0..8   (9 Remediate nodes)
ID_TRUTH = 300
ID_ESTIMATE = 301
ID_ERROR_LINE = 302
ID_TITLE = 400
ID_STATUS = 401

WHITE = (0.95, 0.95, 0.95)
AMBER = (1.0, 0.75, 0.1)
GREEN = (0.35, 0.9, 0.35)
BLUE = (0.3, 0.6, 1.0)


class SceneLabelsNode(Node):

    def __init__(self):
        super().__init__('scene_labels')

        self.status = None
        self.truth = None
        self.estimate = None

        self.pub = self.create_publisher(MarkerArray, '/ampora/scene_labels', LATCHED)
        self.create_subscription(String, '/ampora/planner_status', self.on_status, 10)
        self.create_subscription(PoseStamped, '/ampora/ground_truth', self.on_truth, 10)
        self.create_subscription(PoseStamped, '/ampora/pose_estimate', self.on_estimate, 10)

        # Republish periodically so an RViz started later still picks the
        # labels up even if the latched sample was missed.
        self.create_timer(2.0, self.publish_labels)
        self.publish_labels()

        self.get_logger().info('scene_labels up: publishing RViz annotations')

    def on_status(self, msg):
        try:
            self.status = json.loads(msg.data)
        except ValueError:
            self.get_logger().warn('could not parse planner status for display')
            return
        self.publish_labels()

    def on_truth(self, msg):
        self.truth = (msg.pose.position.x, msg.pose.position.y)

    def on_estimate(self, msg):
        self.estimate = (msg.pose.position.x, msg.pose.position.y)
        self.publish_labels()

    def _text(self, marker_id, text, x, y, scale=0.26, colour=WHITE):
        marker = Marker()
        marker.header.frame_id = MAP_FRAME
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'ampora_labels'
        marker.id = marker_id
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD
        marker.pose.position.x = float(x)
        marker.pose.position.y = float(y)
        marker.pose.position.z = 0.2
        marker.pose.orientation.w = 1.0
        marker.scale.z = scale
        marker.color.r, marker.color.g, marker.color.b = colour
        marker.color.a = 1.0
        marker.text = text
        return marker

    def publish_labels(self):
        markers = MarkerArray()

        # Pipeline stages along the bottom, one per grid column.
        for i, name in enumerate(STAGES):
            markers.markers.append(self._text(ID_STAGE + i, name, i, -1.05))

        # Environment tiers down the left, one per grid row.
        for j, name in enumerate(ENVIRONMENTS):
            markers.markers.append(
                self._text(ID_ENVIRONMENT + j, name, -1.30, j, scale=0.24))

        # Every Remediate cell, drawn where the path can detour to it. Text is
        # deliberately just "Remediate", not the full node name: at this grid's
        # 1-unit cell spacing, the full "Remediate|Stage|Env" string (~19
        # chars) renders wider than the gap between adjacent Remediate columns
        # and overlaps its neighbours. Position already conveys stage/env, so
        # the short label is both correct and legible.
        for i, r in enumerate(REMEDIATE_NODES):
            rx, ry = NODE_LAYOUT[r]
            markers.markers.append(
                self._text(ID_REMEDIATE + i, 'Remediate', rx, ry - 0.25, scale=0.14, colour=AMBER))

        markers.markers.append(self._text(
            ID_TITLE,
            'AMPORA|risk-map:dark=hotspot|planned-path:red',
            3.0, 5.0, scale=0.30))

        markers.markers.append(self._text(
            ID_STATUS, self._status_text(), 3.0, -1.60, scale=0.26, colour=GREEN))

        markers.markers.extend(self._pose_markers())

        self.pub.publish(markers)

    def _pose_markers(self):
        """True and estimated cell, drawn as spheres joined by an error line.

        Deliberately not arrows. The filter estimates a discrete (stage,
        environment) cell and has no heading to report, so an arrow would be
        drawing a direction that does not exist. The gap between the two
        spheres is the localization error, and the line makes it legible.
        """
        out = []
        # The estimate is a large translucent halo and the truth a small solid
        # core, so the common case where they coincide still reads as "locked
        # on" rather than one marker vanishing inside the other.
        if self.estimate is not None:
            out.append(self._sphere(ID_ESTIMATE, self.estimate, BLUE, scale=0.46, alpha=0.45))
        if self.truth is not None:
            out.append(self._sphere(ID_TRUTH, self.truth, GREEN, scale=0.24))
        if self.truth is not None and self.estimate is not None:
            out.append(self._error_line(ID_ERROR_LINE, self.truth, self.estimate))
        return out

    def _sphere(self, marker_id, cell, colour, scale=0.38, alpha=1.0):
        marker = Marker()
        marker.header.frame_id = MAP_FRAME
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'ampora_labels'
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(cell[0])
        marker.pose.position.y = float(cell[1])
        marker.pose.position.z = 0.15
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = scale
        marker.color.r, marker.color.g, marker.color.b = colour
        marker.color.a = alpha
        return marker

    def _error_line(self, marker_id, a, b):
        marker = Marker()
        marker.header.frame_id = MAP_FRAME
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'ampora_labels'
        marker.id = marker_id
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.05
        marker.color.r, marker.color.g, marker.color.b = AMBER
        marker.color.a = 0.9 if a != b else 0.0  # hide when the estimate is exact
        marker.points = [
            Point(x=float(a[0]), y=float(a[1]), z=0.15),
            Point(x=float(b[0]), y=float(b[1]), z=0.15),
        ]
        return marker

    def _status_text(self):
        """Compact, space-free status.

        RViz renders the space character very wide in TEXT_VIEW_FACING markers,
        so a normal sentence gets strewn across the whole viewport. Single
        tokens joined by punctuation render tightly and stay readable.
        """
        if not self.status:
            return 'waiting-for-planner-status'

        cost = self.status.get('cost')
        touched = self.status.get('vertices_touched_count')
        total = self.status.get('vertices_total')

        route = 'via-Remediate' if any(r in self.status.get('path', []) for r in REMEDIATE_NODES) else 'direct-fast-path'

        overrides = self.status.get('active_overrides') or {}
        cve = ','.join(overrides) if overrides else 'none'

        return 'route={}|cost={}\nreplan-touched={}/{}-vertices|CVE={}'.format(
            route, cost, touched, total, cve)


def main(args=None):
    rclpy.init(args=args)
    node = SceneLabelsNode()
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
