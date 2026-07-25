#!/usr/bin/env bash
#
# Capture ROS2 evidence for the assignment report.
#
# Runs the AMPORA node graph headless, records the node and topic graph plus
# sample messages from every topic, and writes everything to evidence/.
# Intended for a headless lab VDI where RViz is not available.
#
# Usage, from the repository root:
#
#     ./scripts/capture_evidence.sh
#     ./scripts/capture_evidence.sh 40        # run for 40 seconds
#
set -uo pipefail

DURATION="${1:-30}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${REPO_ROOT}/ros2_ws"
OUT="${REPO_ROOT}/evidence"

# --- locate a ROS2 installation -------------------------------------------
#
# ROS setup scripts reference unbound variables internally, so "set -u" has to
# be relaxed around every source or they abort the script.
source_ros() {
  set +u
  # shellcheck disable=SC1090
  source "$1"
  set -u
}

if [ -z "${ROS_DISTRO:-}" ]; then
  for distro in jazzy humble iron foxy; do
    if [ -f "/opt/ros/${distro}/setup.bash" ]; then
      source_ros "/opt/ros/${distro}/setup.bash"
      break
    fi
  done
fi

if [ -z "${ROS_DISTRO:-}" ]; then
  echo "ERROR: no ROS2 installation found under /opt/ros." >&2
  echo "Source your ROS2 setup.bash first, then re-run." >&2
  exit 1
fi

echo "Using ROS2 ${ROS_DISTRO}"

# --- build ----------------------------------------------------------------
cd "${WS}"
echo "Building ampora_planner ..."
colcon build --packages-select ampora_planner || exit 1
source_ros install/setup.bash

mkdir -p "${OUT}"

# --- run the graph in the background --------------------------------------
#
# The launch is wrapped in "timeout -s INT" so it always stops on its own.
# Signalling ros2 launch by hand and waiting on it is unreliable: it can sit in
# its own shutdown path and never reap, which hangs the whole script.
echo "Launching node graph for ${DURATION}s ..."
timeout -s INT "${DURATION}" \
  ros2 launch ampora_planner ampora_demo.launch.py \
  use_rviz:=false tick_period:=0.6 vuln_period:=5.0 \
  > "${OUT}/launch_output.txt" 2>&1 &
LAUNCH_PID=$!

cleanup() {
  kill -INT "${LAUNCH_PID}" 2>/dev/null || true
  pkill -INT -f 'ampora_planner' 2>/dev/null || true
}
trap cleanup EXIT

# Give the graph time to come up and discover each other.
sleep 6

# --- graph structure ------------------------------------------------------
{
  echo "=== ros2 node list ==="
  ros2 node list
  echo
  echo "=== ros2 topic list -t ==="
  ros2 topic list -t
  echo
  echo "=== ros2 topic info (per AMPORA topic) ==="
  for topic in $(ros2 topic list | grep '^/ampora/'); do
    echo "--- ${topic} ---"
    ros2 topic info "${topic}"
    echo
  done
} > "${OUT}/node_and_topic_graph.txt" 2>&1

# --- sample messages ------------------------------------------------------
#
# --full-length is required: without it ros2 topic echo clips long strings with
# an ellipsis, which would truncate the planner status JSON mid field.
ECHO_ONCE=(ros2 topic echo --once --full-length)

"${ECHO_ONCE[@]}" /ampora/planner_status   > "${OUT}/planner_status.txt"   2>&1
"${ECHO_ONCE[@]}" /ampora/remediation_path > "${OUT}/remediation_path.txt" 2>&1
"${ECHO_ONCE[@]}" /ampora/risk_map         > "${OUT}/risk_map.txt"         2>&1
"${ECHO_ONCE[@]}" /ampora/pose_estimate    > "${OUT}/pose_estimate.txt"    2>&1
"${ECHO_ONCE[@]}" /ampora/scanner          > "${OUT}/scanner.txt"          2>&1

# Capture replans happening live: watch status while a CVE raises and clears.
timeout 12 ros2 topic echo --full-length /ampora/planner_status \
  > "${OUT}/planner_status_stream.txt" 2>&1

# Let the run finish so the log covers a full CVE raise and clear cycle. The
# timeout wrapper ends it, so this wait always returns.
wait "${LAUNCH_PID}" 2>/dev/null || true
trap - EXIT
sleep 1

# --- summary --------------------------------------------------------------
{
  echo "=== replan summary (from launch output) ==="
  grep -E '\[(startup|vuln_event|risk_map_update)\]' "${OUT}/launch_output.txt" || true
  echo
  echo "=== localization error trace ==="
  grep -oE 'error=[0-9]+ cells  mean=[0-9.]+' "${OUT}/launch_output.txt" || true
} > "${OUT}/summary.txt" 2>&1

echo
echo "Evidence written to ${OUT}:"
ls -1 "${OUT}"
echo
echo "For the report, also capture these two screenshots interactively:"
echo "  rqt_graph                                          # node and topic graph"
echo "  ros2 launch ampora_planner ampora_demo.launch.py   # RViz risk map + path"
