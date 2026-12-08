#!/usr/bin/env bash
set -e

source "/opt/ros/${ROS_DISTRO}/setup.bash"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/opt/matplotlib-cache}"
mkdir -p "${MPLCONFIGDIR}"
export PYTHONPATH="/ws/src/dual_elfin03_planner/src:${PYTHONPATH:-}"
# The HPS compose overlay exposes the host's live /dev tree here.  Keep the
# historical in-container aliases working while their targets can disappear
# and reappear during a hot unplug/replug.
if [ -d /host/dev ]; then
  ln -sfn /host/dev/hps_ft_left /dev/hps_ft_left
  ln -sfn /host/dev/hps_ft_right /dev/hps_ft_right
fi
if [ -f /ws/devel/setup.bash ]; then
  source /ws/devel/setup.bash
fi

exec "$@"
