# AIML ZG528 Assignment 2: AMPORA

**Group 5, Software Bots domain (DevSecOps / MLOps), continued from Assignment 1.**

AMPORA (Autonomous MLOps Pipeline Orchestration and Remediation Agent) treats a
CI/CD and MLOps pipeline as the environment a mobile robot navigates. The
mapping is applied consistently across every part of the assignment:

| Robotics concept | AMPORA equivalent |
|---|---|
| Robot pose `(x, y, theta)` | `(pipeline stage, security posture, remediation strategy)` |
| Range sensor reading | Security scanner probe score `z` in `[0, 1]` |
| Occupancy grid | Per cell probability of a vulnerability hotspot |
| Obstacle appearing | A CVE firing and spiking an edge cost |
| Path to goal | Cheapest route through the remediation workflow graph |

## Repository layout

```
Group_5_..._Notebook.ipynb     Part B, all sub-parts A to F (Colab ready)
Group_5_..._Report.pdf         Report, 4 pages
AIML_ZG528_A2_PartA_...md      Part A, FAR Planner paper study
ros2_ws/src/ampora_planner/    ROS2 package (sub-parts A, B and C)
scripts/capture_evidence.sh    Headless evidence capture for the report
evidence/                      Captured ROS2 output from a real run
requirements.txt               Python dependencies
```

## ROS2 package

Sub-parts A (Markov localization), B (grid mapping) and C (D\* Lite planning)
run as a live ROS2 node graph, not just in the notebook.

```
 scanner_publisher ──/ampora/scanner──┬──► markov_localizer
        │                             │           │
        │                             │   /ampora/pose_estimate
   /ampora/ground_truth               │           │
        │                             └──────────►│
        ▼                                         ▼
   (diagnostic only)                         grid_mapper
                                                  │
                                          /ampora/risk_map
                                                  │
 vuln_event_publisher ──/ampora/vuln_events──► dstar_planner
                                                  │
                                    /ampora/remediation_path
                                    /ampora/planner_status
```

### Topics

| Topic | Type | Publisher |
|---|---|---|
| `/ampora/scanner` | `std_msgs/Float32` | scanner_publisher |
| `/ampora/ground_truth` | `geometry_msgs/PoseStamped` | scanner_publisher |
| `/ampora/belief` | `std_msgs/Float32MultiArray` | markov_localizer |
| `/ampora/pose_estimate` | `geometry_msgs/PoseStamped` | markov_localizer |
| `/ampora/risk_map` | `nav_msgs/OccupancyGrid` | grid_mapper |
| `/ampora/vuln_events` | `std_msgs/String` (JSON) | vuln_event_publisher |
| `/ampora/remediation_path` | `nav_msgs/Path` | dstar_planner |
| `/ampora/planner_status` | `std_msgs/String` (JSON) | dstar_planner |
| `/ampora/scene_labels` | `visualization_msgs/MarkerArray` | scene_labels |

The risk map is published as a standard `nav_msgs/OccupancyGrid` and the plan as
a standard `nav_msgs/Path`, so both render directly in RViz with no custom
plugin. Ground truth is published only so localization error can be measured;
nothing in the estimation chain subscribes to it.

### Reading the RViz view

```
                    AMPORA|risk-map:dark=hotspot|planned-path:red

   Excellent  |                                          |
   Good       |     lighter cells = low risk             |
   Moderate   |======== red line: planned route =========|
   Poor       |                          BLACK = hotspot |
   Critical   |            \/ dip to Remediate           |
              +------------------------------------------+
               Commit Build Scan Train Validate Deploy Monitor

              route=via-Remediate|cost=20.06
              replan-touched=3/8-vertices|CVE=Scan->Train
```

- **Grid cells** are the risk map. Light means low probability of a
  vulnerability hotspot, black means high. Mid grey is the 0.5 prior, meaning
  that cell has not been observed yet.
- **Columns** are pipeline stages, **rows** are security posture bins. Both are
  labelled by the `scene_labels` node.
- **Red line** is the current plan: the cheapest route from `Commit` to
  `Monitor` that D\* Lite has found. Normally it runs straight along the
  Moderate row. When a CVE raises the cost of `Scan -> Train`, it dips down to
  the amber `Remediate` node between Scan and Train and comes back up. That
  V-shaped bend is the replan: the planner has decided that patching and
  rescanning is now cheaper than pushing a known-vulnerable build forward.
  The line is a route through the workflow graph, not a physical trajectory.
- **Green sphere** is the true cell, **translucent blue halo** is the
  estimated cell. When they coincide the filter is locked on, and an amber
  line joins them when they are not. Deliberately spheres rather than arrows:
  the filter estimates a discrete cell and has no heading to report, so an
  arrow would draw a direction that does not exist.
- **Green text** underneath is live planner status, including how many vertices
  the last replan re-expanded.

The labels are published by `scene_labels`, which exists purely for
visualization. No other node subscribes to it and the graph behaves identically
without it.

### Design notes

**Algorithms are separated from ROS.** Everything under
`ampora_planner/ampora_core/` is plain Python and numpy with no `rclpy` import,
so the full test suite runs on a machine with no ROS2 installed. The files under
`ampora_planner/nodes/` are thin wrappers that only do message conversion and
topic plumbing.

**No custom message package.** Standard message types cover every topic, which
keeps this a single pure `ament_python` package. There is no `ament_cmake`
interface package to build, which is one less thing to fail on a restricted lab
image.

**No scipy dependency.** The Gaussian CDF and PDF in the beam sensor model are
implemented on `math.erf`. The nodes need nothing beyond `numpy` on top of a
standard `ros-base` install.

**D\* Lite runs with `h = 0`.** Pipeline stages have no metric embedding, so
there is no admissible distance estimate between, say, `Scan` and `Deploy`.
A zero heuristic is the honest choice rather than an invented one. This is a
legitimate degenerate case that reduces to incremental Dijkstra while keeping
the property the planner is actually used for: a cost change re-expands only
the vertices it affects.

## Build and run

Requires ROS2 Humble, Iron or Jazzy. Verified on Jazzy (Ubuntu 24.04).

```bash
cd ros2_ws
colcon build --packages-select ampora_planner
source install/setup.bash

# full graph with RViz
ros2 launch ampora_planner ampora_demo.launch.py

# headless, for a VDI with no display
ros2 launch ampora_planner ampora_demo.launch.py use_rviz:=false
```

Launch arguments: `tick_period` (default 1.0), `vuln_period` (8.0), `seed` (0),
`total_ticks` (0 means run indefinitely), `use_rviz` (true).

Nodes can also be run individually:

```bash
ros2 run ampora_planner scanner_publisher
ros2 run ampora_planner markov_localizer
ros2 run ampora_planner grid_mapper
ros2 run ampora_planner dstar_planner
ros2 run ampora_planner vuln_event_publisher
```

### Capturing evidence for the report

```bash
./scripts/capture_evidence.sh 30
```

Writes the node and topic graph, sample messages from every topic, a live
replan trace and a summary into `evidence/`. Works headless. For the two
screenshots the report needs, run `rqt_graph` and the RViz launch interactively.

## Tests

```bash
# with ROS2
cd ros2_ws && colcon test --packages-select ampora_planner
colcon test-result --verbose

# without ROS2, anywhere
cd ros2_ws/src/ampora_planner && python -m pytest test -q
```

35 tests covering the planner, the Bayes filter, the log odds map and the beam
sensor model. The planner tests include a randomised comparison against a
reference Dijkstra across 200 risk maps, checked both before and after an
incremental cost change.

## Results from a real run

From `evidence/summary.txt`:

| Trigger | Vertices re-expanded |
|---|---|
| Initial plan from scratch | 8 of 8 |
| CVE raises `Scan -> Train` | 3 of 8 |
| CVE cleared | 3 of 8 |

A single edge cost change re-expands 3 of 8 vertices instead of all 8. This is
the locality property that motivates an incremental planner, and it is the same
property the FAR Planner paper studied in Part A exploits at a much larger
scale.

Localization error over a run falls from 7 cells to 0 as the belief sharpens.
The error does not reach zero immediately because the scanner likelihood depends
only on posture, not on stage, so the sensor carries no direct information about
the stage axis. That is a property of the sensor model and is documented in
`ampora_core/localization.py`.

## Notebook

`Group_5_Software_Bot_AMPORA_Assignment2_Notebook.ipynb` covers all six Part B
sub-parts. It is self contained and writes its figures to a `figures/`
directory beside itself, so it runs unchanged on Colab or locally.

```bash
pip install -r requirements.txt
jupyter notebook Group_5_Software_Bot_AMPORA_Assignment2_Notebook.ipynb
```

## Group members

| Name | BITS ID |
|---|---|
| MIR SHOAIB ALI | 2024AC05244 |
| SHREEMOYEE BHATTACHARYYA | 2024AC05523 |
| NIMTHA MANOHAR | 2024AC05587 |
| ADITHYA M SASI | 2024AC05785 |
| A ANANTHA PADMANABHA | 2024AC05798 |
