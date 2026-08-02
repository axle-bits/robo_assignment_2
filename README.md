# AIML ZG528 Assignment 2: AMPORA

**Group 5, Software Bots domain (DevSecOps / MLOps), continued from Assignment 1.**

AMPORA (Autonomous MLOps Pipeline Orchestration and Remediation Agent) treats a
CI/CD and MLOps pipeline as the environment a mobile robot navigates. The
mapping is applied consistently across every part of the assignment:

| Robotics concept | AMPORA equivalent |
|---|---|
| Robot pose `(x, y, theta)` | `(pipeline stage, environment tier, remediation strategy)` |
| Range sensor reading | Security scanner probe score `z` in `[0, 1]` |
| Occupancy grid | Per cell probability of a vulnerability hotspot |
| Obstacle appearing | A CVE firing and spiking an edge cost |
| Path to goal | Cheapest route through the remediation workflow graph |
| Environment promotion | Deploy tier advance (Dev -> Staging -> Prod) |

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

The D\* Lite planning graph itself has 30 nodes: 7 pipeline stages x 3
environment tiers (`Dev` / `Staging` / `Prod`) gives 21 core nodes, plus 9
Remediate nodes — one per environment tier at each of `Scan`, `Train` and
`Validate`, the stages where a patch-and-retry detour makes sense. The
`/ampora/risk_map` `OccupancyGrid` published by `grid_mapper` covers only the
21 core cells (`width: 7`, `height: 3`); the 9 Remediate nodes are not
separately gridded — each inherits the risk of the (stage, environment) cell
it detours from.

### Reading the RViz view

```
                    AMPORA|risk-map:dark=hotspot|planned-path:red

   Prod      |                                          |
   Staging   |======== red line: planned route =========|
   Dev       |     lighter cells = low risk              |
             |                          BLACK = hotspot |
             +------------------------------------------+
              Commit Build Scan Train Validate Deploy Monitor

             replan-touched=2/30-vertices|CVE=Scan|Dev->Train|Dev
```

(Not shown above: each environment row also has amber `Remediate` cells
sitting just below `Scan`, `Train` and `Validate` — 3 per environment tier,
9 in total — which the route can dip into and back out of.)

- **Grid cells** are the risk map. Light means low probability of a
  vulnerability hotspot, black means high. Mid grey is the 0.5 prior, meaning
  that cell has not been observed yet.
- **Columns** are pipeline stages, **rows** are environment tiers
  (`Prod`/`Staging`/`Dev`). Both are labelled by the `scene_labels` node.
- **Red line** is the current plan: the cheapest route from `Commit|Dev` to
  `Monitor|Prod` that D\* Lite has found. `vuln_event_publisher` fires the CVE
  on `Scan -> Train` in **all three** environment tiers at once, modelling a
  vulnerability in a shared dependency — spiking one lane only is trivially
  bypassed by promoting to another tier first and crossing the un-spiked copy
  of the same edge there, so all three lanes are spiked together. When that
  lands on an edge the current route actually needs, the plan genuinely dips
  down into one of the nine amber `Remediate` cells and back up — a
  patch-and-rescan detour that is cheaper than pushing a known-vulnerable
  build forward. The captured run confirms this directly:
  `evidence/summary.txt` shows repeated `[vuln_event]` replans routing
  through `Remediate|Scan|Dev` and `Remediate|Scan|Staging` as the CVE lands
  on whichever lane the route is currently using, and
  `evidence/rviz_screenshot.png` (captured live on the BITS Virtual Cloud
  Labs VDI — see `evidence/bits_vdi_session.png` for the lab-session record)
  shows one such moment: `route=via-Remediate|cost=23.94`. The line is a
  route through the workflow graph, not a physical trajectory.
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

**D\* Lite runs with a real, admissible heuristic.** The state space is a
genuine 2D grid — 7 pipeline stages by 3 environment tiers — so every node has
a `(stage, environment)` coordinate and the Manhattan distance between two
nodes, times the cheapest possible per-hop cost (`MIN_EDGE_COST`, 1.0), is a
true lower bound on the remaining cost. That is what `config.heuristic`
computes, and D\* Lite uses it directly in its key calculation. Entering a
`Remediate` node costs one extra hop before the route can continue, so the
estimate adds one hop for a Remediate destination; exiting one is an ordinary
forward hop and needs no compensation. The heuristic is admissible but
deliberately not claimed to be *consistent*, because direction costs are
asymmetric (a rollback costs more than an advance) — admissibility is what
D\* Lite's correctness argument actually requires. `test_config.py` checks
`heuristic(a, b) <=` the true Dijkstra cost for every ordered pair of the 30
nodes across the uniform prior and five random risk maps.

**The heuristic does not speed this graph up, and that is reported as
measured.** On the notebook's initial solve, against Section B's learned risk
map, it trims heap pops from 28 to 27 — about 4%. On this package's
uniform-prior graph it saves nothing at all: 30 pops either way.
`MIN_EDGE_COST` is 1.0 while real edge costs after risk penalties run roughly
4.0 to 7.0, so the bound is four to seven times looser than reality: far too
loose to prune a graph this small and this densely connected. No speed-up is
claimed on the strength of it (`test_dstar_lite.py` asserts only that the
heuristic never makes things *worse* and agrees with `h=0` on cost). The
property the planner is actually used for is unaffected either way: a cost
change re-expands only the vertices it affects.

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
replan trace and a summary into `evidence/`. Works headless. The two
screenshots the report needs (`evidence/rqt_graph.png`,
`evidence/rviz_screenshot.png`) are captured interactively — run `rqt_graph`
and the RViz launch and screenshot both. The evidence currently checked in
was captured live on the BITS Virtual Cloud Labs VDI
(`evidence/bits_vdi_session.png`, `evidence/bits_vdi_desktop.png` are the
lab-session record).

## Tests

```bash
# with ROS2
cd ros2_ws && colcon test --packages-select ampora_planner
colcon test-result --verbose

# without ROS2, anywhere
cd ros2_ws/src/ampora_planner && python -m pytest test -q
```

48 tests covering the planner, the Bayes filter, the log odds map and the beam
sensor model. The planner tests include a randomised comparison against a
reference Dijkstra across 200 risk maps, checked both before and after an
incremental cost change, and an all-pairs check that the D\* Lite heuristic
never exceeds the true shortest cost between any two of the 30 nodes.

## Results from a real run

From `evidence/summary.txt` (captured live on the BITS Virtual Cloud Labs
VDI, ROS2 Jazzy, 30-node stage x environment graph, post multi-lane-CVE fix):

| Trigger | Vertices re-expanded |
|---|---|
| Initial plan from scratch | 30 of 30 |
| Shared CVE raises `Scan -> Train` in all 3 environments | 0, then 7, then 3 of 30 (one re-expansion per environment lane's override landing) |
| CVE cleared | 3, then 4, then 2 of 30 |

`vuln_event_publisher` publishes the CVE as three near-simultaneous messages,
one per environment lane (modelling one shared-dependency vulnerability
affecting Dev, Staging and Prod alike), so each event shows up as three
consecutive replans in the log rather than one. None of them re-expands
anywhere near all 30 vertices — the largest single re-expansion in this
raise/clear cycle touched 7. The route captured mid-event
(`evidence/summary.txt`, the `Scan|Staging -> Remediate|Scan|Staging ->
Train|Staging` line) shows the plan genuinely dip into `Remediate`, cost
rising from 22.6 to 24.6; clearing the override brings it back down. This is
the locality property that motivates an incremental planner, and it is the
same property the FAR Planner paper studied in Part A exploits at a much
larger scale.

Localization error over this run starts at 7 cells, falls to 0 within nine
ticks, and then spikes back to 6 cells on two further occasions (each time a
promotion resets the stage estimate) before settling again. That shape is
worth reading carefully, because the two grid axes are not observed the same
way.

The **environment tier** estimate is genuinely data driven. The scanner's
expected reading is a function of the tier alone (`CELL_TO_ZSTAR` in
`ampora_core/config.py` gives Dev 0.20, Staging 0.35, Prod 0.50), so each scan
carries real information about which row the pipeline is on and the belief
sharpens onto it from evidence.

The **stage** estimate is not. Because `CELL_TO_ZSTAR` does not vary along the
stage axis, the likelihood is flat across all 7 stages within a row: no scan
ever tells the filter which column it is in. The stage marginal is driven
entirely by the motion model prior, which is forward biased and treats
`Monitor` as a self-absorbing end state, so probability mass drains into
`Monitor` and stays there. The captured run makes this unmistakable — the
MAP stage estimate is `Monitor` on 42 of the run's 43 ticks; the one
exception is the very first tick, still on the uniform prior before any
update has happened, which resolves to `Commit` on a tie-break. From the
first real update onward it never leaves `Monitor`. Only the tier estimate
ever moves. This is a structural observability limit of the sensor model,
not a tuning problem.

So the error trace is really a picture of the *ground truth* moving against a
pinned stage estimate. The long stretches at 0 error are ticks where the
pipeline genuinely is sitting at `Monitor` in a correctly identified tier: the
estimate is right because the prior happens to point where the truth ended up,
not because the filter resolved the stage from evidence. The 6-cell spikes are
promotion events — the simulator advances the tier and resets the stage to
`Commit`, a 6-stage jump in one tick — and the error then walks back down to 0
as the *pipeline* advances from `Commit` toward `Monitor` again, one stage per
tick, while the estimate stays put. Reading it as "the belief sharpens onto
the truth" would overstate what the sensor supports on the stage axis. Making
that axis genuinely observable would need a scanner whose expected reading
also varies by stage, which is a model change deliberately out of scope here.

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
