"""Scanner publisher: the sensing front end of the AMPORA graph.

Steps the ground truth pipeline simulator on a timer and publishes, per tick:

    /ampora/scanner       std_msgs/Float32        the scanner reading z
    /ampora/ground_truth  geometry_msgs/PoseStamped   the true cell

Ground truth is published only so the localization error can be measured and
logged. Nothing downstream of the localizer consumes it, which keeps the
estimation problem honest.
"""

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float32

from ..ampora_core.config import MAP_FRAME, POSTURE_BINS, STAGES
from ..ampora_core.simulator import PipelineSimulator


class ScannerPublisher(Node):

    def __init__(self):
        super().__init__('scanner_publisher')

        self.declare_parameter('tick_period', 1.0)
        self.declare_parameter('seed', 0)
        self.declare_parameter('total_ticks', 0)  # 0 means run indefinitely

        period = self.get_parameter('tick_period').value
        seed = int(self.get_parameter('seed').value)
        self.total_ticks = int(self.get_parameter('total_ticks').value)

        self.sim = PipelineSimulator(seed=seed)

        self.scan_pub = self.create_publisher(Float32, '/ampora/scanner', 10)
        self.truth_pub = self.create_publisher(PoseStamped, '/ampora/ground_truth', 10)
        self.timer = self.create_timer(period, self.on_tick)

        self.get_logger().info(
            'scanner_publisher up: period={}s seed={} total_ticks={}'.format(
                period, seed, self.total_ticks or 'unlimited'))

    def on_tick(self):
        if self.total_ticks and self.sim.tick >= self.total_ticks:
            self.get_logger().info('reached total_ticks, halting simulation')
            self.timer.cancel()
            return

        state = self.sim.step()
        z = self.sim.sample_scan()

        self.scan_pub.publish(Float32(data=float(z)))

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = MAP_FRAME
        pose.pose.position.x = float(state['stage'])
        pose.pose.position.y = float(state['posture_bin'])
        pose.pose.position.z = float(state['posture'])  # raw 0-10 score
        pose.pose.orientation.w = 1.0
        self.truth_pub.publish(pose)

        self.get_logger().info(
            'tick {:>3}  true=({}, {})  posture={:.2f}  scan z={:.3f}'.format(
                state['tick'],
                STAGES[state['stage']],
                POSTURE_BINS[state['posture_bin']],
                state['posture'],
                z))


def main(args=None):
    rclpy.init(args=args)
    node = ScannerPublisher()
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
