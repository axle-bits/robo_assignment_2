# Part A - Research Paper Study
### Paper: *FAR Planner: Fast, Attemptable Route Planner using Dynamic Visibility Update* (Yang, Cao, Zhu, Oh, Zhang - CMU Robotics Institute, arXiv:2110.09460)

## I. Objective
The paper proposes a visibility-graph-based path planning framework (FAR Planner) that incrementally builds and maintains a two-layer visibility graph in real time, enabling fast re-planning and "attemptable" navigation - discovering a route to the goal by opportunistically exploring unknown space rather than only committing to confirmed-free space.

## II. Domain
Mobile robot path planning/navigation autonomy for ground and aerial vehicles operating in unknown or partially known environments, using range-sensor (Lidar) data - validated in field-robotics settings including the DARPA Subterranean Challenge.

## III. Scope of the Work
The scope covers: (1) polygon extraction from Lidar point clouds via image-processing (border-following + vertex simplification); (2) an incremental two-layer (local + global) visibility-graph construction and maintenance algorithm; (3) breadth-first search over the graph for low-latency (~10ms) shortest-path queries, with dynamic-obstacle edge removal/reconnection; (4) a 3D multi-layer extension for aerial platforms; (5) benchmarking against A*, D* Lite, RRT*, BIT*, and SPARS across simulated (indoor, campus, tunnel) and real-world environments. The work assumes pose estimation (odometry) and low-level control are handled by external modules - it addresses only the global route-planning layer.

## IV. Key Areas Open for Future Enhancement/Optimization
- Dead-end and dynamic-obstacle handling relies on binary visibility-edge removal/reconnection rather than a probabilistic confidence measure, which could reduce unnecessary re-plans in cluttered dynamic scenes.
- The 3D multi-layer v-graph for aerial vehicles is only a preliminary result with a fixed 1m layer spacing - adaptive layer resolution based on local obstacle density is unexplored.
- Polygon extraction depends on hand-tuned image-processing thresholds (blur kernel, inner-angle cutoff ζ), which is sensitive to sensor noise; a learned segmentation module could replace this and generalize better across sensor types.
- The framework is single-agent/single-CPU-thread with no multi-robot or distributed map-merging mechanism - relevant for search-and-rescue swarm extensions.

## V. Key Design Aspects by Phase of Mobile Robotics

**A. Deployment Platform** - Evaluated on a physical ground UGV (1.5-2 m/s) in real-world indoor-to-outdoor and DARPA SubT settings, and a simulated aerial quadrotor-style platform (4 m/s) on a campus model. Both share the same core pipeline; the aerial variant adds a 3D multi-layer polygon representation.

**B. Sensors & Types** - Primary exteroceptive sensor is a Velodyne Puck Lidar for obstacle/range data; the ground platform additionally carries a 640×360 camera and MEMS IMU fused via an external laser-visual-inertial odometry module. Sensing is almost entirely exteroceptive/range-based - no dedicated proprioceptive sensing is discussed beyond what feeds the odometry stack.

**C. Perception (Measurement & Motion Model)** - Perception is geometric/deterministic rather than probabilistic: Lidar points become a binary traversability image, get blurred, and are contour-extracted into polygons (Suzuki-Abe border-following + Douglas-Peucker simplification). Motion/pose estimation itself is delegated entirely to an external odometry module; the paper's own "sensor model" is this obstacle-to-polygon conversion, not a beam/likelihood model.

**D. Localization & Mapping** - The paper is mapping-centric, not localization-centric: it maintains a two-layer visibility graph (local layer refreshed per sensor frame, global layer merged and vertex-voted over time using robust fitting for outlier rejection), while robot pose itself is assumed given from upstream odometry - closer to "mapping with known poses" than full SLAM.

**E. Trajectory Planning** - Path search is breadth-first over the sparse visibility graph, connecting robot and goal vertices via non-blocking visibility edges for sub-10ms replanning. The planner supports "attemptable" search through combined free+unknown space (opportunistic, backtracks from dead-ends) versus conservative free-space-only search.

**F. Control Technique** - FAR Planner does not implement low-level control itself; it hands the planned route to an external local planner ("FALCO") that generates kinodynamically feasible trajectories and way-point-following commands. FAR Planner sits purely at the global/route-planning layer above this control stack.

**G. Communication Infrastructure** - No IoT/cloud/WiFi layer is described; the system runs entirely onboard a single computer (4.1GHz i7) per vehicle. Communication is limited to internal module-to-module message passing (via the open-source Autonomous Exploration Development Environment), with no multi-robot networking or cloud offload discussed.
