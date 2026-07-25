"""Scene annotation for RViz.

    in   /ampora/planner_status  std_msgs/String (JSON)
    out  /ampora/scene_labels    visualization_msgs/MarkerArray

Without this node the RViz scene is a grid of coloured cells, a line and two
arrows, with nothing to say what any axis means. This node turns the state
space into readable text: stage names along the bottom, posture bins down the
left, the Remediate branch marked in place, and a live readout of the current
plan cost and how many vertices the last replan touched.

All visualization concerns live here. The estimation and planning nodes publish
data only, and none of them depend on this node running.
"""

import json

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from ..ampora_core.config import (
    MAP_FRAME,
    NODE_LAYOUT,
    POSTURE_BINS,
    REMEDIATE,
    STAGES,
)

LATCHED = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

# Marker id ranges, kept apart so updating one group never clobbers another.
ID_STAGE = 0
ID_POSTURE = 100
ID_REMEDIATE = 200
ID_TITLE = 201
ID_STATUS = 202

WHITE = (0.95, 0.95, 0.95)
AMBER = (1.0, 0.75, 0.1)
GREEN = (0.4, 0.9, 0.4)


class SceneLabelsNode(Node):

    def __init__(self):
        super().__init__('scene_labels')

        self.status = None
        self.pub = self.create_publisher(MarkerArray, '/ampora/scene_labels', LATCHED)
        self.create_subscription(String, '/ampora/planner_status', self.on_status, 10)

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

        # Posture bins down the left, one per grid row.
        for j, name in enumerate(POSTURE_BINS):
            markers.markers.append(
                self._text(ID_POSTURE + j, name, -1.30, j, scale=0.24))

        # The Remediate branch node, drawn where the path detours to it.
        rx, ry = NODE_LAYOUT[REMEDIATE]
        markers.markers.append(
            self._text(ID_REMEDIATE, REMEDIATE, rx, ry - 0.40, scale=0.24, colour=AMBER))

        markers.markers.append(self._text(
            ID_TITLE,
            'AMPORA|risk-map:dark=hotspot|planned-path:red',
            3.0, 5.0, scale=0.30))

        markers.markers.append(self._text(
            ID_STATUS, self._status_text(), 3.0, -1.60, scale=0.26, colour=GREEN))

        self.pub.publish(markers)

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

        # Only the branch choice matters here; the rest of the route is already
        # obvious from the drawn line.
        route = 'via-Remediate' if REMEDIATE in self.status.get('path', []) else 'direct-fast-path'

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
