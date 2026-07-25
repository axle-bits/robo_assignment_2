"""Bring up the full AMPORA sense -> localize -> map -> plan graph.

    ros2 launch ampora_planner ampora_demo.launch.py
    ros2 launch ampora_planner ampora_demo.launch.py use_rviz:=false

On a headless lab VDI pass use_rviz:=false and capture evidence with
scripts/capture_evidence.sh instead.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    tick_period = LaunchConfiguration('tick_period')
    vuln_period = LaunchConfiguration('vuln_period')
    seed = LaunchConfiguration('seed')
    total_ticks = LaunchConfiguration('total_ticks')
    use_rviz = LaunchConfiguration('use_rviz')

    rviz_config = os.path.join(
        get_package_share_directory('ampora_planner'), 'rviz', 'ampora.rviz')

    return LaunchDescription([
        DeclareLaunchArgument('tick_period', default_value='1.0',
                              description='Seconds between pipeline ticks.'),
        DeclareLaunchArgument('vuln_period', default_value='8.0',
                              description='Seconds between CVE raise/clear events.'),
        DeclareLaunchArgument('seed', default_value='0',
                              description='Simulator seed, for reproducible runs.'),
        DeclareLaunchArgument('total_ticks', default_value='0',
                              description='Stop after N ticks. 0 runs indefinitely.'),
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='Set false on a headless VDI.'),

        # RViz needs its fixed frame to exist in the TF tree. Nothing here does
        # real coordinate transforms, so one static identity transform is enough.
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='ampora_static_tf',
            arguments=[
                '--x', '0', '--y', '0', '--z', '0',
                '--yaw', '0', '--pitch', '0', '--roll', '0',
                '--frame-id', 'map', '--child-frame-id', 'ampora_base',
            ],
            output='screen',
        ),

        Node(
            package='ampora_planner', executable='scanner_publisher',
            name='scanner_publisher', output='screen',
            parameters=[{
                'tick_period': tick_period,
                'seed': seed,
                'total_ticks': total_ticks,
            }],
        ),
        Node(
            package='ampora_planner', executable='markov_localizer',
            name='markov_localizer', output='screen',
        ),
        Node(
            package='ampora_planner', executable='grid_mapper',
            name='grid_mapper', output='screen',
        ),
        Node(
            package='ampora_planner', executable='dstar_planner',
            name='dstar_planner', output='screen',
        ),
        Node(
            package='ampora_planner', executable='vuln_event_publisher',
            name='vuln_event_publisher', output='screen',
            parameters=[{'period': vuln_period}],
        ),

        # Text annotations for RViz. Pure presentation: no other node depends
        # on it, and the graph behaves identically without it.
        Node(
            package='ampora_planner', executable='scene_labels',
            name='scene_labels', output='screen',
        ),

        Node(
            package='rviz2', executable='rviz2', name='rviz2',
            arguments=['-d', rviz_config],
            condition=IfCondition(use_rviz),
            output='screen',
        ),
    ])
