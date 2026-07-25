import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'ampora_planner'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Group 5',
    maintainer_email='adithya.m.sasi@gmail.com',
    description='AMPORA localization, risk mapping and D* Lite planning as a ROS2 node graph.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'scanner_publisher = ampora_planner.nodes.scanner_publisher:main',
            'markov_localizer = ampora_planner.nodes.markov_localizer:main',
            'grid_mapper = ampora_planner.nodes.grid_mapper:main',
            'dstar_planner = ampora_planner.nodes.dstar_planner:main',
            'vuln_event_publisher = ampora_planner.nodes.vuln_event_publisher:main',
            'scene_labels = ampora_planner.nodes.scene_labels:main',
        ],
    },
)
