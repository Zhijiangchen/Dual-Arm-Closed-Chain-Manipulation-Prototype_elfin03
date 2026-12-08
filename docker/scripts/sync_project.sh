#!/usr/bin/env bash
set -euo pipefail
project_root=${PROJECT_ROOT:-/opt/dual_elfin03_project}
package_root="${project_root}/src"
source_root=${WS:-/ws}/src
mkdir -p "${source_root}"
find "${source_root}" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
for package_dir in "${package_root}"/*; do
  package_name=$(basename "${package_dir}")
  if [[ -f "${package_dir}/package.xml" ]]; then
    cp -a "${package_dir}" "${source_root}/"
  fi
done

# Windows edits can introduce CRLF into executable shebangs (python\r).
# Normalize copied source only; leave host checkout and binary assets alone.
find "${source_root}" -type f \( -name '*.py' -o -name '*.sh' \) \
  -exec sed -i 's/\r$//' {} +

# Windows checkouts do not preserve Unix executable bits. Make ROS Python
# entrypoints executable every time packages are synchronized into /ws/src.
find "${source_root}" -type f -path '*/scripts/*.py' -exec chmod 0755 {} +

# Normalize Elfin xacro includes after every copy. Some vendor archives contain
# absolute /home/<user>/... paths; those paths can never work inside Docker.
description_urdf="${source_root}/dual_elfin03_description/urdf"
if [[ -d "${description_urdf}" ]]; then
  while IFS= read -r -d '' xacro_file; do
    sed -E -i \
      's#filename="[^"]*materials\.xacro"#filename="$(find dual_elfin03_description)/urdf/materials.xacro"#g' \
      "${xacro_file}"
    sed -E -i \
      's#filename="[^"]*elfin_robot\.gazebo"#filename="$(find dual_elfin03_description)/urdf/elfin_robot.gazebo"#g' \
      "${xacro_file}"
    sed -E -i \
      's#filename="[^"]*elfin_transmission\.xacro"#filename="$(find dual_elfin03_description)/urdf/elfin_transmission.xacro"#g' \
      "${xacro_file}"
  done < <(find "${description_urdf}" -type f -name '*.xacro' -print0)
fi
echo "Synchronized ROS packages into ${source_root}"
