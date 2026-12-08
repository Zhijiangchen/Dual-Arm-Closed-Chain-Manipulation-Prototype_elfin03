#!/usr/bin/env bash
set -euo pipefail

# One-time host setup for two identical CH340-based HPS-FT060E sensors.
# The adapters have no usable unique serial, so left/right identity is tied to
# the confirmed physical USB topology: left=3-2, right=5-2.

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run once as root: sudo bash docker/scripts/install_hps_ft_devices.sh" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RULE_SOURCE="${PROJECT_DIR}/docker/udev/99-hps-ft060e.rules"
RULE_TARGET="/etc/udev/rules.d/99-hps-ft060e.rules"

install -m 0644 "${RULE_SOURCE}" "${RULE_TARGET}"
udevadm control --reload-rules
udevadm trigger --subsystem-match=tty
udevadm settle

echo "Installed ${RULE_TARGET}"
for side in left right; do
  alias_path="/dev/hps_ft_${side}"
  if [[ -e "${alias_path}" ]]; then
    echo "${side}: ${alias_path} -> $(readlink -f "${alias_path}")"
  else
    echo "${side}: ${alias_path} is not present; connect it to its fixed USB port"
  fi
done

echo "One-time setup complete. Recreate the Docker service once; later sensor reconnects are automatic."
