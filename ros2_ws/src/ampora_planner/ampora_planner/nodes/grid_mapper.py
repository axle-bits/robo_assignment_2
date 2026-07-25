"""Risk grid mapping node (Assignment 2, Part B-B).

    in   /ampora/scanner       std_msgs/Float32
    in   /ampora/pose_estimate geometry_msgs/PoseStamped
    out  /ampora/risk_map      nav_msgs/OccupancyGrid

The map is published as a real nav_msgs/OccupancyGrid rather than a custom
message, so RViz renders it with no extra tooling. A risk grid is an occupancy
grid: the quantity per cell is the probability that the cell is a genuine
vulnerability hotspot instead of the probability it is physically blocked.

The map is latched (transient local durability) so RViz and the planner both
receive the current map immediately on subscribing, rather than waiting for the
next tick.
"""

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32

from ..ampora_core.config import MAP_FRAME, N_POSTURE, N_STAGES, POSTURE_BINS, STAGES
from ..ampora_core.mapping import RiskGridMapper

LATCHED = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


class GridMapperNode(Node):

    def __init__(self):
        super().__init__('grid_mapper')

        self.mapper = RiskGridMapper()
        self.latest_scan = None

        self.map_pub = self.create_publisher(OccupancyGrid, '/ampora/risk_map', LATCHED)
        self.create_subscription(Float32, '/ampora/scanner', self.on_scan, 10)
        self.create_subscription(PoseStamped, '/ampora/pose_estimate', self.on_pose, 10)

        # Publish the uniform prior straight away so subscribers always have a
        # valid map, even before the first scan lands.
        self.publish_map()
        self.get_logger().info('grid_mapper up: {}x{} log-odds risk grid'.format(N_STAGES, N_POSTURE))

    def on_scan(self, msg):
        self.latest_scan = float(msg.data)

    def on_pose(self, msg):
        if self.latest_scan is None:
            # Pose arrived before any scan. Nothing to fold in yet.
            return

        stage = int(round(msg.pose.position.x))
        posture = int(round(msg.pose.position.y))
        if not (0 <= stage < N_STAGES and 0 <= posture < N_POSTURE):
            self.get_logger().warn('pose ({}, {}) outside the grid, ignoring'.format(stage, posture))
            return

        self.mapper.update(stage, posture, self.latest_scan)
        self.publish_map()

        probability = self.mapper.as_probability()[stage, posture]
        self.get_logger().info(
            'mapped ({}, {})  z={:.3f}  P(hotspot)={:.3f}'.format(
                STAGES[stage], POSTURE_BINS[posture], self.latest_scan, probability))

    def publish_map(self):
        probability = self.mapper.as_probability()

        grid = OccupancyGrid()
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.header.frame_id = MAP_FRAME
        grid.info.resolution = 1.0
        grid.info.width = N_STAGES
        grid.info.height = N_POSTURE
        # Offset by half a cell so cell centres land on integer coordinates,
        # which is what the planner path uses for its waypoints.
        grid.info.origin.position.x = -0.5
        grid.info.origin.position.y = -0.5
        grid.info.origin.orientation.w = 1.0

        # OccupancyGrid data is row major with x fastest, so the index is
        # posture * width + stage.
        data = [0] * (N_STAGES * N_POSTURE)
        for stage in range(N_STAGES):
            for posture in range(N_POSTURE):
                value = int(round(float(probability[stage, posture]) * 100.0))
                data[posture * N_STAGES + stage] = max(0, min(100, value))
        grid.data = data

        self.map_pub.publish(grid)


def main(args=None):
    rclpy.init(args=args)
    node = GridMapperNode()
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
