# Assignment 2 (AMPORA) improvement design

Date: 2026-08-01
Status: approved by group, ready for implementation plan

## 1. Motivation

An independent review (spec compliance check, two parallel deep-dive agents on
the ROS2 code and the notebook/report, plus direct inspection of the gitignored
design notes) found the submission strong overall — real, tested algorithms
(35/35 tests pass, D* Lite cross-checked against Dijkstra over 200 maps) and a
well-suited domain premise. It also found concrete, fixable gaps:

- The D* Lite world is only 8 nodes (7 pipeline stages + one `Remediate`
  branch) with no spatial metric, forcing `h=0` — a valid but weak story.
- Part E's CNN is a hand-set, untrained fixed blur kernel, not a trained model.
- Part D's RL-vs-baseline result (23.30 vs 23.27) is a near-exact statistical
  tie per the group's own analysis (Monte Carlo noise + a discount-factor
  artifact), reported without caveat.
- The RNN's reported MAE (0.283) is below the theoretical noise floor (0.479)
  because it's measured on 7 points from a single run — a lucky small sample.
- Report PDF has formatting bugs (`&mdash;` entities, truncated table
  columns) and cites `ROS2_BITS_VirtualLabs_Setup.md`, a gitignored file that
  won't exist in the submission.
- ROS2 evidence looks like it came from a personal machine, not the BITS
  Virtual Cloud Labs VDI, which is a separately-scored rubric line.

This design addresses all of these except the last, which is a live
verification step to run with the user at the end (not something to design).

## 2. World model: 2D stage x environment grid

Replace the 8-node named-branch workflow graph with a real 2D lattice shared
across Localization (A), Mapping (B), and Planning (C):

- **Columns (7)**: `Commit, Build, Scan, Train, Validate, Deploy, Monitor`
  (pipeline stage — unchanged names).
- **Rows (3)**: `Dev, Staging, Prod` (deployment environment tier).
- **Remediation cells (9)**: one per `(stage, environment)` pair at the
  `Scan`, `Train`, and `Validate` columns, each reachable only from and
  returning only to its corresponding `(stage, env)` cell (patch-and-retry
  detour, environment-scoped so there's no cross-environment ambiguity in
  D* Lite's routing).
- **Total: 21 + 9 = 30 cells**, versus the current 8 nodes.
- **Start** = `(Commit, Dev)`. **Goal** = `(Monitor, Prod)`.
- **4-connected moves**, each a real CI/CD operation:
  - right = stage advance (cheap)
  - left = stage rollback (expensive)
  - up = promote to next environment tier (moderate)
  - down = demote/rollback environment (expensive, worse than a same-tier
    rollback)
  - down into a Remediation cell / up back out (patch-and-retry)
- **Edge cost** = direction-based engineering cost + `RISK_SCALE *
  P(hotspot at destination)`, read from the shared occupancy/risk grid —
  same mechanism as today, just over the larger grid. Exact per-direction
  cost constants and `RISK_SCALE` are deliberately not pinned here — they
  get set during implementation via the closed-form analysis described in
  Section 3's Part D redesign, so the RL comparison has a real, verified gap
  rather than arbitrary numbers.
- **Heuristic**: `h(u) = (|Δstage| + |Δenv| to goal) * min_edge_cost` —
  a real, admissible Manhattan-distance heuristic, computed once via BFS on
  the static grid structure (independent of the risk-driven costs that
  change during replanning, so it stays valid across every replan).

**Semantic change**: security posture stops being a spatial axis and becomes
a latent scalar that sets each cell's expected scanner reading (`z*`) —
consistent with treating risk/occupancy as a *value at a position*, not a
position itself. Agreed with the user as the correct simplification for this
pass (the alternative, a 3D stage x environment x posture grid, was
explicitly rejected as too large for today's scope).

## 3. Section-by-section changes

**A — Markov Localization**: same discrete Bayes filter (predict/update),
now over the 30-cell grid instead of the 35-cell (stage x posture) grid.
Transition model reframed around the 4 grid moves instead of stage-only
advance/rollback. Sensor likelihood keyed off `(stage, env)` cell identity
instead of posture bin.

**B — Grid SLAM**: same log-odds occupancy recursion, same inverse sensor
model, now over the 30-cell grid. Neighbour-spillover update extends to all
4-connected neighbours instead of just stage-adjacent cells.

**C — D* Lite**: same algorithm (`g`/`rhs`/priority-queue/`k_m`), now with
the Manhattan heuristic instead of `h=0`. Add an instrumented comparison:
priority-queue pops for the initial solve under `h=0` vs. the new heuristic,
to quantify the search-size reduction the heuristic buys — new evidence that
wasn't possible in the old design.

**D — RL on the planner**: reframe the stochastic-cost decision using the new
grid's richer branch set (push forward vs. drop into Remediation vs. demote
environment). Before running any simulation: compute the relevant branch
costs in closed form and tune `P_EVENT`/spike cost/branch costs so there's a
deliberate, solid gap (not a coincidental near-tie) — verified analytically
first, not just re-rolled until it looks better. Switch `gamma` to `1.0`
(undiscounted total pipeline cost, matching how the result is already
reported and removing the discount-factor artifact the old design had). Add
a `P_EVENT` sweep showing the learned greedy policy flip at the
analytically-predicted break-even point.

**E(i) — CNN**: replace the fixed 3x3 blur kernel with a trained single
conv layer (3x3 kernel + bias, manual gradient descent — same from-scratch
numpy style as the existing RNN, no new dependency). Supervision target:
empirical hotspot frequency per grid cell, computed by running the simulator
many times (e.g. 300 runs) and averaging where true state visits low-posture
conditions per cell. Train on many `(single noisy run's risk grid, empirical
ground truth)` pairs with a train/val split, report a loss curve, and compare
trained-CNN error vs. old-fixed-kernel error vs. raw-unsmoothed error, all
against held-out ground truth.

**E(ii) — RNN**: keep the existing from-scratch Elman network and training
loop. Change the evaluation: instead of reporting MAE on the single 12-tick
real run (7 forecast points), evaluate on ~100 held-out synthetic test
trajectories, report mean +/- 95% CI, and compare against a naive persistence
baseline on the same test set. Keep the real-run forecast plot as
illustration, but the headline number becomes the statistically robust one.

**F — RL replacing localization**: same Q-learning state-estimator design,
now over the 30-cell grid. Expect the same honest finding (RL likely still
loses to the Bayes filter) — keep that framing, it's a genuine strength of
the existing report.

## 4. Report rebuild

No editable source exists for the current report PDF (confirmed — only the
final PDF is in the repo), so it will be rebuilt rather than patched:

- Regenerate via a pipeline that won't reintroduce the `&mdash;` entity bug
  or table truncation (real unicode em-dash characters, no HTML entities;
  the truncating Part A table becomes flowing bullets instead of a rigid
  table).
- Fix the dangling ROS2 citation to point at `README.md` / `ros2_ws/`
  instead of the gitignored `ROS2_BITS_VirtualLabs_Setup.md`.
- Add three sections prompted by today's viva-prep discussion:
  - **Significance of the work** — one framing paragraph (Section G's
    existing Performance/Safety/Productivity content already supports this).
  - **Hyperparameter tuning** — a compact table of every learned
    component's hyperparameters (Q-learning planner and localizer:
    alpha/gamma/eps/episodes; RNN: hidden size/window/lr/epochs; CNN: kernel
    size/lr/epochs) with values used. At least the RL/RNN learning rates
    will come from an actual small sweep run during implementation, not
    invented after the fact, so the claim is genuine.
  - **Impact of AI/ML** — contrasting where RL/CNN/RNN helped vs. didn't,
    reusing Section G's existing honest framing.
- Given the larger grid's results plus three new sections, content will be
  kept dense (compressed tables/figures, short takeaways) to hold the 4-page
  limit; detailed explanation goes in the notebook markdown instead, which
  isn't page-limited.

## 5. ROS2 sync

- Update `ros2_ws/src/ampora_planner/ampora_planner/ampora_core/config.py`
  to the new grid (nodes, edges, costs) so notebook and ROS2 stay in sync,
  per the repo's existing convention.
- `markov_localizer` and `grid_mapper` nodes updated for the new grid shape;
  `dstar_planner` updated for the new heuristic.
- Rebuild via `colcon` in the `Ubuntu-24.04` WSL distro (confirmed to have
  ROS2 Jazzy at `/opt/ros/jazzy`) and recapture `evidence/` there — a real,
  independently-verified run rather than static review.
- Existing test suite (`test_dstar_lite.py`, `test_localization.py`,
  `test_mapping.py`, `test_sensor_model.py`) extended for the new grid
  shape/heuristic; must continue to pass, including the Dijkstra
  cross-check.

## 6. BITS Virtual Cloud Labs evidence (deferred)

Out of scope for this design/implementation pass. Once everything above is
built and verified in WSL, produce a short checklist for capturing real
evidence from the actual BITS VDI portal and walk the user through it live.

## 7. Out of scope for this pass

- The originally-considered full 3D (stage x environment x posture) grid —
  rejected as too large for today's timeline.
- Any change to the beam sensor model itself (carried over unchanged from
  Assignment 1).
- Part A (FAR Planner paper study) content — not part of the reviewed gaps.

## 8. Risks

- Larger grid + redesigned D/E sections + three new report sections is a
  lot of surface area for one day; report page-budget is the tightest
  constraint (see Section 4).
- Touching Section A/B's grid shape means re-verifying the Bayes filter and
  log-odds map still behave sensibly at the new scale — not just that tests
  pass, but that the reported figures (belief convergence, risk map
  build-up) still tell a clean story.
- ROS2 node updates for the new grid need a real WSL colcon build + test
  pass before evidence is recaptured, not just notebook-side verification.
