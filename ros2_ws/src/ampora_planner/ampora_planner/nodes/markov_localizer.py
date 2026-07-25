"""Markov localization node (Assignment 2, Part B-A).

    in   /ampora/scanner       std_msgs/Float32
    out  /ampora/belief        std_msgs/Float32MultiArray   full 7x5 posterior
    out  /ampora/pose_estimate geometry_msgs/PoseStamped    MAP cell

Also subscribes to /ampora/ground_truth purely to log the Manhattan error per
tick. That subscription is diagnostic: it never touches the belief.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, MultiArrayDimension

from ..ampora_core.config import MAP_FRAME, N_POSTURE, N_STAGES, POSTURE_BINS, STAGES
from ..ampora_core.localization import MarkovLocalizer


class MarkovLocalizerNode(Node):

    def __init__(self):
        super().__init__('markov_localizer')

        self.localizer = MarkovLocalizer()
        self.truth = None
        self.errors = []

        self.belief_pub = self.create_publisher(Float32MultiArray, '/ampora/belief', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/ampora/pose_estimate', 10)

        self.create_subscription(Float32, '/ampora/scanner', self.on_scan, 10)
        self.create_subscription(PoseStamped, '/ampora/ground_truth', self.on_truth, 10)

        self.get_logger().info(
            'markov_localizer up: {}x{} belief grid, uniform prior'.format(N_STAGES, N_POSTURE))

    def on_truth(self, msg):
        self.truth = (int(round(msg.pose.position.x)), int(round(msg.pose.position.y)))

    def on_scan(self, msg):
        belief = self.localizer.step(float(msg.data))
        stage, posture = self.localizer.estimate()

        self.belief_pub.publish(self._belief_msg(belief))

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = MAP_FRAME
        pose.pose.position.x = float(stage)
        pose.pose.position.y = float(posture)
        pose.pose.orientation.w = 1.0
        self.pose_pub.publish(pose)

        if self.truth is None:
            self.get_logger().info(
                'estimate=({}, {})  confidence={:.3f}'.format(
                    STAGES[stage], POSTURE_BINS[posture], self.localizer.max_probability()))
            return

        error = abs(stage - self.truth[0]) + abs(posture - self.truth[1])
        self.errors.append(error)
        self.get_logger().info(
            'estimate=({}, {})  confidence={:.3f}  error={} cells  mean={:.2f}'.format(
                STAGES[stage], POSTURE_BINS[posture],
                self.localizer.max_probability(), error, float(np.mean(self.errors))))

    @staticmethod
    def _belief_msg(belief):
        msg = Float32MultiArray()
        stage_dim = MultiArrayDimension(label='stage', size=N_STAGES, stride=N_STAGES * N_POSTURE)
        posture_dim = MultiArrayDimension(label='posture', size=N_POSTURE, stride=N_POSTURE)
        msg.layout.dim = [stage_dim, posture_dim]
        msg.data = [float(v) for v in belief.flatten()]
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = MarkovLocalizerNode()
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
