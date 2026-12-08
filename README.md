<div align="center">

# 🤖 Dual Elfin03 — Cooperative Manipulation and Closed-Chain Control

### Vision-Guided Grasping · Adaptive Compliance · Coordinated Transport

[![ROS Melodic](https://img.shields.io/badge/ROS-Melodic%20Morenia-22314E?style=for-the-badge&logo=ros&logoColor=white)](https://wiki.ros.org/melodic)
[![Ubuntu](https://img.shields.io/badge/Ubuntu-Linux-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)](https://ubuntu.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Python](https://img.shields.io/badge/Python-2%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)

[![MuJoCo](https://img.shields.io/badge/MuJoCo-Physics%20Simulation-005A9C?style=flat-square)](https://mujoco.org/)
[![Pinocchio](https://img.shields.io/badge/Pinocchio-Kinematics%20%26%20Dynamics-8E44AD?style=flat-square)](https://github.com/stack-of-tasks/pinocchio)
[![HPP-FCL](https://img.shields.io/badge/HPP--FCL-Collision%20Detection-6B7280?style=flat-square)](https://github.com/humanoid-path-planner/hpp-fcl)
[![RealSense](https://img.shields.io/badge/Intel%20RealSense-D415-0071C5?style=flat-square&logo=intel&logoColor=white)](https://www.realsenseai.com/)
[![FoundationPose](https://img.shields.io/badge/FoundationPose-6D%20Pose%20Estimation-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://github.com/NVlabs/FoundationPose)
[![HansRobot](https://img.shields.io/badge/HansRobot-2%20%C3%97%20Elfin03-D32F2F?style=flat-square)](#2-network-configuration-for-two-physical-robots)
[![HPS](https://img.shields.io/badge/HPS--FT060E-6D%20Force%20%2F%20Torque-E67E22?style=flat-square)](#3-hps-ft060e-six-axis-force-torque-sensors)
[![Control](https://img.shields.io/badge/Control-Adaptive%20Admittance%20%2B%20Closed%20Chain-007ACC?style=flat-square)](#9-stage-4-closed-chain-transport-and-hybrid-forceposition-control)

**12-DOF Bimanual Robotics · RGB-D Perception · Collision-Aware Planning · Force/Position Control · Sim-to-Real**

</div>

---

## 🌍 Project Background

Cooperative manipulation with two robotic arms makes it possible to handle objects whose geometry, size, or stability requirements are difficult to satisfy using a single manipulator. The central challenge is to coordinate two end effectors in a shared workspace, reach consistent grasp configurations, establish secure bilateral contact, and transport the object while respecting closed-chain kinematic constraints and regulating internal grasping forces.

This project investigates **vision-guided dual-arm motion planning, adaptive compliant grasping, and robust closed-chain cooperative transport** using two six-axis HansRobot Elfin03 manipulators. It integrates RGB-D object pose estimation, custom collision-aware planning, synchronized pre-grasp and grasp motions, six-axis force/torque processing, online environment identification, adaptive admittance control, and prioritized closed-chain motion control.

The system supports both MuJoCo simulation and physical experiments. Simulation uses computed-torque control; the physical robot uses the manufacturer's TCP position/velocity servo interface. The shared planning and grasp/transport algorithms are maintained across these hardware boundaries without pretending that position commands are torque commands.

The framework uses **ROS1 Melodic, Pinocchio/HPP-FCL, and custom planning and control algorithms; it does not use MoveIt**. This manual documents the nodes, parameters, and commands described in the supplied project documentation, rather than introducing hypothetical interfaces.

## 🧩 System Architecture

```mermaid
flowchart TD
    A["RGB-D D415 + segmentation"] --> B["FoundationPose 6D object pose"]
    B --> C["20 s pose sampling + normalization"]
    D["Manual world-frame XYZ/RPY"] --> E["Target selection"]
    C --> E
    E --> F["Stage 1: Dual-arm IK / RRT / collision checking / time parameterization"]
    F --> G["Stage 2: J6 roll alignment + linear TCP approach"]
    G --> H["Stage 3: TARE / contact search / five-step force ramp"]
    H --> I["Adaptive admittance + environment identification"]
    I --> J["Stage 4: Closed-chain transport + hybrid force/position control"]
    K["HPS-FT060E / MuJoCo virtual F/T"] --> H
    K --> I
    K --> J
    J --> L["MuJoCo computed torque"]
    J --> M["Physical dual TCP ServoJ"]
    L --> N["Joint feedback and diagnostics"]
    M --> N
    N --> F
    N --> J
    J --> O["Optional placement / release / 10 cm retreat / RRT return"]
    O --> E
```

## 📚 Contents

- [Visual Grasping and Full-Cycle Execution](#visual-grasping-and-full-cycle-execution)
- [Unified Docker Deployment for Vision and ROS](#unified-docker-deployment-for-vision-and-ros)
- [0. System Boundaries and Recommended Testing Order](#0-system-boundaries-and-recommended-testing-order)
- [1. Current Stage Status](#1-current-stage-status)
- [2. Network Configuration for Two Physical Robots](#2-network-configuration-for-two-physical-robots)
- [3. HPS-FT060E Six-Axis Force/Torque Sensors](#3-hps-ft060e-six-axis-force-torque-sensors)
- [4. Docker Setup](#4-docker-setup)
- [5. Stage 1 — Initial Configuration to PreGrasp](#5-stage-1--initial-configuration-to-pregrasp)
- [6. Stage 2 — PreGrasp to Grasp](#6-stage-2--pregrasp-to-grasp)
- [7. Stage 3 — Grasp Pose to Target Grasping Force](#7-stage-3--grasp-pose-to-target-grasping-force)
- [8. Continuous Execution](#8-continuous-execution)
- [9. Stage 4 — Closed-Chain Transport and Hybrid Force/Position Control](#9-stage-4--closed-chain-transport-and-hybrid-forceposition-control)
- [10. Independent Tests and Diagnostics](#10-independent-tests-and-diagnostics)
- [11. Configuration File Index](#11-configuration-file-index)

## Visual Grasping and Full-Cycle Execution

See the [visual grasp deployment guide](src/rrt_visual_grasp/README.md) for the visual and full-cycle entry point:

```text
D415 / local FoundationPose
→ 20-second pose averaging for each cycle
→ PreGrasp / Grasp → Existing closed-chain transport
→ Retreat 10 cm in the reverse direction of each TCP
→ RRT return to the initial joint configuration
```

Manual XYZ/RPY inputs and the existing transport loop are retained. New parameters are `target_source`, `finish_cycle`, and `project_loop`; the original manual workflow remains the default.

To recognize and grasp once, transport a specified number of times, retreat, and return, append the following to `docker/visual.py run`:

```text
transport_loop:=false transport_cycle_count:=5 finish_cycle:=true project_loop:=false
```

`transport_cycle_count` is the total number of complete transport paths (default 1), not the number of individual segments. For counts greater than 1, the sum of each row of `delta_position_columns` must be zero to prevent discontinuities between repetitions. For example, a 0.30 m upward movement followed by only 0.25 m downward movement is invalid. Grasping is maintained throughout without resampling or realignment. After the final pass and measured motion stabilization, release, retreat 10 cm, and return to the initial configuration, assuming the placed object is supported at the endpoint. The existing `transport_loop:=true` means an infinite loop and cannot be combined with a finite count greater than 1.

Both visual and manual modes execute the original second stage in each cycle: after reaching PreGrasp, rotate only the left and right J6 joints to align tool roll, then approach along each TCP's local +Z. In `pregrasp_grasp.yaml`, `worldXAxis: [0, 1, 0]` aligns local TCP X with the projection of world +Y onto the tool XY plane. Visual mode no longer skips this step; it does not recalibrate the camera or change the hand-eye matrix. The 10 cm retreat retains the current orientation without J6 alignment.

The physical transport reference preserves each TCP's orientation at transport entry and changes only object XYZ. Actual orientation may still drift. The real-hardware override enables `maximum_orientation_drift_degrees: 5.0` and `stop_on_joint_limit: true`. A measured TCP deviation greater than 5° triggers a fault; transport also stops when measured joints or candidate commands reach planning safety limits, rather than clipping to hard limits and continuing integration. Existing fault-triggered command cessation and driver timeout handling remain in effect; they cannot guarantee the object never touches the table before stopping. `Transport entry` logs initial joints and fixed orientations; `Transport tracking` logs both orientation deviations and measured joints every two seconds. Fault reasons are retained and automatic restart is prohibited. These measures protect against and diagnose drift and limit clipping; the reported left-wrist rotation has not yet been root-cause validated on hardware.

Before retreat planning, the object obstacle is updated from the grasp relationship captured at actual contact completion/transport entry and the measured joints at transport exit, subtracting the compliant grasp increments accumulated during transport. Planned-versus-actual contact offsets are no longer counted as object movement. Visual mode retains the visual scene for the cycle without resampling. Only gripper-object contact is allowed during retreat; collisions involving force sensors, wrists, and the table are still checked.

The placement snapshot includes the transport baseline, measured joints, source scene, placement scene, and right-arm-derived object pose. Inspect it while the ROS master is running:

```bash
rosparam get /dual_elfin03_cycle/placement_snapshot
```

The Python update requires rebuilding on the Ubuntu host with `python3 docker/visual.py build --nvidia` and restarting the session. Entering an old container does not update `/ws/src`.

## Unified Docker Deployment for Vision and ROS

*Updated on 2026-11-08, as recorded in the project manual.*

### 📷 Local FoundationPose (default)

The default uses local FoundationPose, without prompting for cloud SSH credentials. Copy the complete `box6d` directory to the Ubuntu Docker host, for example `$HOME/box6d`, including:

- `envs/foundationpose_env.tar.gz`
- `FoundationPose/`
- `datasets/box_d415/`

The Windows path `C:\Users\77525\Desktop\box6d` is not automatically accessible in an Ubuntu container. On first startup, `local_pose` extracts the archive into a Docker named volume; subsequent sessions reuse it. Models and source are mounted from `BOX6D_PATH`. The archive is not required in the image build context.

The archived `nvdiffrast` CUDA extension may have been compiled for a cloud GPU. The first `check` recompiles it for the local GPU architecture using `box6d/nvdiffrast-main` and creates a CUDA rasterizer to verify operation, so the initial check may be slow.

On RTX 2060 6 GB, refinement and scoring inference default to a batch size of 16 to reduce peak memory usage for the initial 252 poses. Set `FOUNDATIONPOSE_BATCH_SIZE=8` before startup to reduce peak VRAM further, at the cost of slower inference and potentially different scoring selection compared with a single cloud scoring batch. First startup saves a `.rrt-original` backup beside the corresponding source in the Ubuntu `box6d` directory.

```bash
cd ~/rrt_connect_machine_version/rrt_connect
export BOX6D_PATH="$HOME/box6d"
export DISPLAY=${DISPLAY:-:0}
xhost +si:localuser:root
python3 docker/visual.py build --nvidia
python3 docker/visual.py check --nvidia
python3 docker/visual.py vision-only --nvidia
```

The default starts the local GPU pose service, D415 segmentation container, and Melodic ROS container in sequence. Robot arguments for `run` remain unchanged, including finite transport cycles such as `transport_cycle_count:=5`. Explicitly pass `--cloud` for the legacy cloud workflow. Local mode requires Ubuntu NVIDIA drivers, NVIDIA Container Toolkit, and a usable GPU. `--nvidia` enables the existing GPU configuration for Melodic; the local pose container always requests a GPU.

Local deployment has been statically integrated; image builds, archive extraction, and physical D415 inference still require validation on target Ubuntu.

### 🐳 Compose services and dependencies

No host virtual environment or host installation of PyTorch, RealSense, Ultralytics, or ROS is required. The host needs Linux, Docker Engine, Compose V2, system Python 3 (3.8+), a USB-connected D415, and the existing network/HPS/X11 setup.

| Compose service | Environment and responsibility |
|---|---|
| `melodic` | Existing ROS Melodic/Python 2 image; visual ROS nodes, RRT, grasping and transport control |
| `vision` | Python 3.11; D415, segmentation and local pose requests; SSH tunnel with `--cloud` |
| `local_pose` | CUDA container; extracts local FoundationPose archive on first use and runs pose service |

The vision and ROS containers share atomically updated `/visual_data/<session>/latest_pose.json`, corresponding to host `outputs/visual_grasp/<session>/latest_pose.json`. Each startup creates a new session directory; old sessions are not reused. `docker-compose.vision.yml` configures USB/V4L2 access, shared directories, and a persistent SSH known_hosts volume. It does not use privileged mode or expose the Docker socket to the vision container.

Run from the Ubuntu **rrt_connect repository root**:

```bash
# First use or after code/dependency updates: build three images and compile ROS messages.
python3 docker/visual.py build

# Check ROS, segmentation model, D415 capture, local FoundationPose environment and GPU.
python3 docker/visual.py check

# Run only vision and ROS pose publication, without robot drivers.
python3 docker/visual.py vision-only
```

Builds perform `pip check`, actual model loading, and CPU inference; failure aborts the build. Resolved dependency versions are saved in the vision image at `/opt/vision-resolved-requirements.txt`. Local segmentation defaults to CPU; FoundationPose uses the host NVIDIA GPU. `--nvidia` enables the NVIDIA overlay for the original ROS/MuJoCo container; `local_pose` requires GPU independently.

If an older preflight produces `Permission denied: .../outputs/visual_grasp/session.lock`, Docker created the output directory as root during its first mount. The updated launcher creates and checks host directories before containers start. After stopping the visual session, repair only the shared directory and lock file (preserving existing data):

```bash
sudo chown "$(id -u):$(id -g)" outputs/visual_grasp
if [ -e outputs/visual_grasp/session.lock ]; then
  sudo chown "$(id -u):$(id -g)" outputs/visual_grasp/session.lock
fi
python3 docker/visual.py vision-only --nvidia
```

No image rebuild is needed for this permission fix. Run the launcher as a normal user, not with `sudo python3`. Ubuntu logs supplied on 2026-11-09 confirmed two image builds, Melodic preflight, CPU segmentation inference, and aligned D415 RGB-D capture. They did not validate SSH cloud inference or the full robot workflow.

### 🖥️ Live view, sampling and diagnostics

Live display is enabled by default: the left panel shows current segmentation, and the right panel shows the pose overlay, geometric center in millimetres, and capture age. Capture and display continue during inference. `R` reinitializes the next request; `Q`, Esc, or closing the window exits the vision process, after which the launcher stops the associated ROS session. Use `--no-display` without a desktop. Single-target and class checks remain unchanged. If cloud inference returns no overlay, the right panel uses a blank background, not a fabricated pose visualization.

Vision supplies one target per cycle. With default `pause_capture_after_sample: true`, the 20-second window ends by stopping capture, segmentation, cloud requests and display refresh (the window closes); READY is returned only after in-flight requests finish and pause is confirmed. Planning, grasping, transport, retreat, and return use this fixed target. The next sampling request automatically resumes vision. The local pose service and vision container remain alive but do not participate in motion decisions or continuously update the target. Manual calls in `vision-only` also pause/resume sampling. If pause cannot be confirmed, planning is not started.

At sampling completion, `Visual sampling diagnostics` is logged and feedback includes `sampling_diagnostics`:

| Field | Meaning |
|---|---|
| `accepted_count` | Number of valid independent frames |
| `unmet_conditions` | Unmet frame count, early/late window coverage, or final-frame freshness requirements |
| `first_observation_counts` | First observations counted by capture timestamp |
| `repeat_reads` | Repeated polling of the same timestamp, not additional failed frames |
| `return_latency_seconds` | Local receipt time minus capture time, including inference and transmission |
| `first_observation_age_seconds` | Data age when first read by ROS |

Diagnostics count records observed by ROS, not all cloud requests. The 20-second duration, minimum five frames, and existing thresholds are unchanged.

On resuming vision, the sampling window starts at the capture timestamp of the first qualified new frame after the request and includes that frame. Invalid time/count/coverage causes a new independent window. `sampling_max_attempts: 3` allows at most three total attempts, including the first; each attempt waits at most 120 seconds for a qualified first frame. Feedback `RETRYING` reports progress. Planning waits for the sampling service while the post-return hold controller continues operating. Retries do not mix old windows or relax freshness, pose stability, or hand-eye consistency checks; the latter two failures still fail immediately. After capture and processing pause, freshness is checked again; stale targets are not published. Persistent faults or exhausted retries terminate the workflow. Finite retries cannot guarantee network/cloud availability. Rebuild the ROS image after syncing this update.

Vision mode uses the corrected object geometry: width 131 × depth 124 × height 151 mm, with the 131 × 151 mm face toward the camera. Before 20-second averaging, it performs center-preserving 180° symmetry matching and CAD-to-semantic-object frame transformation. Manual mode still uses a 130 mm cube. Raw cloud overlays may show equivalent axis flips; ROS targets use normalized coordinates. Feedback includes `symmetry_corrections`, `maximum_center_deviation_m`, and rotational deviations.

After the X11 library update, run on the Ubuntu host:

```bash
export DISPLAY=${DISPLAY:-:0}
xhost +si:localuser:root
python3 docker/visual.py build --nvidia
python3 docker/visual.py vision-only --nvidia
```

Each session saves cloud pose responses (excluding large images) in `outputs/visual_grasp/<session>/pose_history.jsonl` and the latest valid overlay in `latest_overlay.jpg`. The history is appended and archived by session.

In another host terminal, compare the most recent 20 seconds using the printed container name and session ID:

```bash
docker exec rrt_vision_<session> python /opt/rrt_visual_grasp/scripts/analyze_pose_history.py /visual_data/<session>/pose_history.jsonl
```

The report distinguishes position deviations of `geometric_center` and `cad_origin`. It is diagnostic only, does not replace ROS sampling validation, and does not change position/rotation thresholds. The development machine completed automated tests only; actual X11 display requires Ubuntu validation.

### 🚀 Run one complete cycle

```bash
python3 docker/visual.py run \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true transport_loop:=false project_loop:=false speed_scale:=1.0
```

In legacy **cloud mode** (`--cloud`), the program asks for the SSH address, port, username and password; the first connection displays the host fingerprint for verification, then stores the host key but not the password. The cloud environment must retain `/mnt/box6d/FoundationPose/live_pose_server.py`, models, and the `foundationpose` environment. The default local mode does not prompt for SSH.

The launcher waits for a fresh, quality-approved visual result before starting `real_stage1234.launch target_source:=vision finish_cycle:=true` in the ROS container. The initial timeout defaults to 600 seconds and can be adjusted with `--startup-timeout`; ROS subsequently resamples each cycle for 20 seconds.

`project_loop:=true` enables complete workflow repetition. `auto_startup:=false` retains manual power-on/enable requirements. The launcher creates session-specific `rrt_vision_<session>` and `rrt_ros_<session>` containers and prints actual names.

> [!WARNING]
> Do not run another robot driver or another program using the D415 at the same time. Ctrl+C, capture exit, or ROS exit causes the launcher to stop the two session containers, without running Compose-wide `down` or stopping unrelated containers.

To enter the ROS container with the loaded workspace and inspect feedback:

```bash
docker exec -it <printed-ROS-container-name> /entrypoint.sh bash
rostopic echo /visual_grasp/feedback
```

See the [visual guide](src/rrt_visual_grasp/README.md) for parameters, manual mode and coordinate conventions. Manual mode retains its original Docker/roslaunch commands. Configuration integration is not on-site acceptance: the development machine had no Docker CLI, D415, or target ROS runtime, so physical full-chain validation was not performed there. Run build/check on target Ubuntu. Existing calibration and geometry checks remain open; see [validation records](docs/VISUAL_CYCLE_VALIDATION.md).

Fixed joint order:

```text
[l_elfin_joint1 ... l_elfin_joint6,
 r_elfin_joint1 ... r_elfin_joint6]
```

## 0. System Boundaries and Recommended Testing Order

The integrated control chain is:

```text
Current dual-arm joint feedback
→ Custom IK / RRT / collision checking / trajectory parameterization
→ PreGrasp
→ Dual-arm roll alignment and linear approach to Grasp
→ HPS-FT060E 20 s TARE (hardware) / XML virtual F/T sensors (MuJoCo)
→ Contact search
→ Five-step grasp force ramp
→ Adaptive compliant admittance stabilization
→ Closed-chain transport
→ Hybrid grasp-force and position control during transport
```

No MoveIt is used. MuJoCo uses computed-torque control; hardware uses the two controllers' TCP `PushServoJ` position/velocity interface. HPS-FT060E software processing is implemented, with raw acquisition supplied by the serial driver (integrated or external). The force-processing input is two standard `geometry_msgs/WrenchStamped` topics, not direct serial access.

First-time testing must follow this order:

1. Docker, X11, NVIDIA and workspace preflight.
2. Individual MuJoCo stage tests.
3. Continuous MuJoCo grasp and transport.
4. Read-only communication with both physical robots.
5. HPS raw data, units, axes, and hardware zero checks.
6. Full-stack preflight with `command_output_enabled:=false`.
7. Low-speed execution of stages 1 and 2.
8. Grasping force and closed-chain transport last.

> [!CAUTION]
> `rosservice call /dual_elfin03_grasp/stop` only stops online references and requests low-level holding; it is not a safety-rated emergency stop. Use the physical emergency stop/controller safety system for mechanical interference, abnormal forces, or uncontrolled communication. Verify all clearances, payload settings, and safety limits before motion.

## 1. Current Stage Status

| Stage | MuJoCo | Physical robot | Entry points |
|---|---|---|---|
| Measured initial pose → PreGrasp | Computed torque | Dual TCP position/velocity references | `mujoco_planning_control.launch` / `real_tcp_planning_control.launch` |
| PreGrasp → Grasp | Computed torque | Dual TCP position/velocity references | `mujoco_pregrasp_grasp_control.launch` / `real_tcp_pregrasp_grasp_control.launch` |
| Grasp → Target force | Computed torque | TCP boundary and HPS V5 processing integrated; raw HPS topics required | `mujoco_adaptive_grasp_control.launch` / `real_adaptive_grasp_control.launch` |
| Stable grasp → Closed-chain transport | Computed torque | Dual TCP position/velocity references | `mujoco_grasp_transport_control.launch` / `real_grasp_transport_control.launch` |
| Hybrid force/position during transport | Grasp admittance retained | HPS V5 processing remains active | Same as above; bumpless transition at state 7 |

### Quick entry point selection

| Task | Terminal 1 | Terminals 2/3 |
|---|---|---|
| MuJoCo: initial → PreGrasp | `mujoco_planning_control.launch` | Automatic mode: none; manual mode: target client |
| MuJoCo: PreGrasp → Grasp | `mujoco_pregrasp_grasp_control.launch` | Stage 1 target followed by stage 2 action |
| MuJoCo: to target force | `mujoco_adaptive_grasp_control.launch` | Monitor only |
| Hardware: initial → PreGrasp | `real_tcp_planning_control.launch` | Send world-frame targets |
| Hardware: PreGrasp → Grasp | `real_tcp_pregrasp_grasp_control.launch` | Stage 2 action |
| Hardware: to target force | Map both HPS serial devices; `real_adaptive_grasp_control.launch` | Integrated acquisition publishes raw forces; verify then call grasp start |
| MuJoCo: full transport | `mujoco_grasp_transport_control.launch` | Monitor grasp and transport |
| Hardware: full transport | Map both HPS devices; `real_grasp_transport_control.launch` | Verify raw forces then call grasp start |

### 1.1 One-command online stage 12 / 123 / 1234

The following six primary entry points automatically coordinate stages without manually publishing trajectories, action goals, or grasp start services. They do not read MAT files. They start from the latest `/joint_states`, perform online custom IK/RRT/collision checking/trajectory parameterization using left/right world-frame TCP targets, and pass the selected stage-1 PreGrasp configuration to stage 2, corresponding to the MATLAB planner. Motion starts only after both stages plan successfully.

This atomic plan-then-execute behavior means that after stage-1 planning success, the robot remains stationary while stage 2 reports progress (e.g. 20%). Wait for `online Stage-12 executing` or `online stage123/1234 references delivered`; do not interrupt stage-2 computation.

```text
Stage 1: Initial configuration → PreGrasp
Stage 2: PreGrasp → Grasp pose
Stage 3: Contact search → Stable grasp force
Stage 4: Closed-chain transport and hybrid force/position control
```

The current installation contract is `l_elfin_base_link=[-0.7,0,0] m`, `r_elfin_base_link=[0.7,0,0] m`, both with `rpy=[0,0,0]`. The left/right `target_xyz/rpy` below specify **stage-1 PreGrasp TCP world poses**, not the final Grasp pose. Nominal approach uses `approachDistance=0.060 m`, `approachDuration=2.0 s`; force-controlled contact search allows up to another `0.025 m` per arm over `12.5 s`. Each arm stops searching when its contact is detected, and the grasp state machine continues. Stage 12 only executes the nominal 60 mm approach.

Planning logs `Planner model mounts`, `Stage-2 model endpoint`, and `Stage-2 model axes`. Verify these during initial hardware validation, then compare measured TCP positions. If model outputs are correct but measured positions differ, calibrate base frames, joint zeros/directions, and tool transforms to match URDF; do not conceal discrepancies by changing target points.

The ROS URDF is the geometric authority. The archived MATLAB URDF retains left +0.6 m and right −0.6 m, differing from the confirmed physical installation; parameter synchronization must not revert this difference. Apart from that installation difference, Python zero-based indexing, Pinocchio collision/kinematic boundaries, and ROS/TCP/HPS interface parameters, the 280 directly comparable leaf planning-YAML parameters were checked against the execution results of `dual_arm_efin3_config.m`.

**MuJoCo:**

```bash
# Stage 12: hold at Grasp without force control.
roslaunch dual_elfin03_bringup mujoco_stage12.launch \
  show_viewer:=true realtime_factor:=1.0 \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  left_target_rpy_degrees:="[0.0,90.0,0.0]" \
  right_target_xyz:="[0.125,0.0,0.065]" \
  right_target_rpy_degrees:="[0.0,-90.0,0.0]" speed_scale:=1.0

# Stage 123: reach and hold target grasp force; no transport.
roslaunch dual_elfin03_bringup mujoco_stage123.launch \
  show_viewer:=true realtime_factor:=1.0 show_runtime_plot:=true \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0

# Stage 1234: complete grasp and closed-chain transport.
roslaunch dual_elfin03_bringup mujoco_stage1234.launch \
  show_viewer:=true realtime_factor:=1.0 show_runtime_plot:=true transport_loop:=false \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0
```

**Physical robots:** first complete preflight with `command_output_enabled:=false` as described later. After verification:

```bash
# Stage 12: initial → PreGrasp → Grasp, then hold.
roslaunch dual_elfin03_bringup real_stage12.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  left_target_rpy_degrees:="[0.0,90.0,0.0]" \
  right_target_xyz:="[0.125,0.0,0.065]" \
  right_target_rpy_degrees:="[0.0,-90.0,0.0]" speed_scale:=1.0

# Stage 123: HPS TARE, contact search, target force; no transport.
roslaunch dual_elfin03_bringup real_stage123.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0

# Stage 1234: full grasp followed automatically by closed-chain transport.
roslaunch dual_elfin03_bringup real_stage1234.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true transport_loop:=false \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0
```

Stage 12 completion:

```bash
rostopic echo /dual_elfin03_online/complete
```

Hardware stages 123/1234 automatically start the integrated left/right HPS serial acquisition and grasp sequence, provided both serial devices were mapped using `docker-compose.hps.yml`. To use external manufacturer nodes, set `start_hps_serial_drivers:=false` and publish the same raw topics.

Stage 1 always starts from measured joints, not twelve zeros. `speed_scale` affects stage-1 time parameterization; keep it at 1.0 for the real online entry points as recommended. `velocity_scale` is the physical execution scale. All three hardware entry points compare planned maximum `dq` against `1.57×velocity_scale` and use the minimum uniform time multiplier that meets the hardware velocity limit. Joint paths and 0.01 s sampling are preserved, stage-1/2 point counts grow automatically, and `dq/ddq` are scaled consistently. The 20 s HPS TARE uses wall-clock time. Asynchronous stage-1 arrival is controlled solely by `trajectory.arrivalLeadArm/arrivalLeadTime` in planning YAML, unchanged in this update.

Hardware stages 123/1234 use a startup handshake: the grasp controller holds the first planned point until both Servo sessions succeed and the driver publishes `/dual_elfin03_driver/streaming_ready=true`, then advances the reference from t=0. This avoids false initial-state mismatch due to handshake duration. If either Servo session is interrupted, ready immediately becomes false and the upper-level sequence stops.

**MAT replay — regression/reproduction only:**

```bash
roslaunch dual_elfin03_bringup mujoco_stage12_mat_replay.launch
roslaunch dual_elfin03_bringup mujoco_stage123_mat_replay.launch
roslaunch dual_elfin03_bringup mujoco_stage1234_mat_replay.launch

# Hardware: preflight with false, then change to true only after verification.
roslaunch dual_elfin03_bringup real_stage12_mat_replay.launch command_output_enabled:=false
roslaunch dual_elfin03_bringup real_stage123_mat_replay.launch command_output_enabled:=false
roslaunch dual_elfin03_bringup real_stage1234_mat_replay.launch command_output_enabled:=false
```

Only these six explicitly named `_mat_replay` alternatives read `grasp_control.home_to_pregrasp_file/pregrasp_to_grasp_file` among the twelve named stage entry points. The online six neither read, generate, nor depend on MAT files.

### Hardware execution boundary

MuJoCo retains the original MATLAB computed-torque controller. Hardware executes the same planning/admittance layer's `q/dq` references through the two controllers' `PushServoJ`. The driver publishes combined 12-axis `/joint_states`, splits the fixed order into two six-axis commands, and converts radians to degrees only at the hardware boundary. It does not disguise torques as positions.

The driver checks trajectory start, joint position range, maximum velocity increment, online-reference timeout, and maximum tracking error. A violation stops both online servo sessions.

For a complete planned trajectory, the driver calculates a uniform time multiplier using `velocity_scale × driver.velocity_limits` as the actual output velocity cap. Only time and `dq` are scaled; the twelve-axis path, relative timing, and asynchronous arrival relationship are unchanged. Logs show `hardware time scale`.

`StartServo` uses `sdk_lookahead_time=0.02 s`, matching the 50 Hz `PushServoJ` period. According to the manufacturer description in the source manual, lookahead smooths positions through low-pass behavior; increasing it also increases position lag. Do not restore the old 0.20 s setting, which was associated with an approximately 0.5 Hz contact force-loop limit cycle. Historical commands are used for tracking-error compensation: measured position is compared with the reference delayed by lookahead, not the latest command. Both logged `ServoJ period` and `lookahead` should equal 0.020 s.

After trajectory time ends, the driver continues holding the final target and publishes `/dual_elfin03_driver/trajectory_complete=true` when measured feedback meets `goal_position_tolerance`. `real_stage12.launch` waits for this rather than relying only on elapsed time.

Stages 123/1234 use a streaming interface with the same velocity constraints: fixed-period resampling before publication and synchronization to the physical servo clock via `streaming_ready`.

## 2. Network Configuration for Two Physical Robots

| Interface | Address / port |
|---|---|
| Left robot | `192.168.1.11` |
| Right robot | `192.168.0.10` |
| Motion port | `10003` |
| XML-RPC status port | `20000` |

The robots are on separate /24 subnets. Two dedicated wired network interfaces are recommended:

```bash
# Left robot interface example
sudo ip addr flush dev enp3s0
sudo ip addr add 192.168.1.20/24 dev enp3s0
sudo ip link set enp3s0 up

# Right robot interface example
sudo ip addr flush dev enp4s0
sudo ip addr add 192.168.0.20/24 dev enp4s0
sudo ip link set enp4s0 up
```

If one NIC connects to a switch, assign two addresses on that interface:

```bash
sudo ip addr add 192.168.1.20/24 dev enp3s0
sudo ip addr add 192.168.0.20/24 dev enp3s0
ip route
```

Use the actual dedicated robot interface names; flushing removes existing addresses. Read-only checks send no motion commands:

```bash
ping -c 3 192.168.1.11
ping -c 3 192.168.0.10
nc -vz 192.168.1.11 10003
nc -vz 192.168.0.10 10003
curl --max-time 3 http://192.168.1.11:20000
curl --max-time 3 http://192.168.0.10:20000
```

Inside the container:

```bash
/docker/scripts/check_real_robot_runtime.sh 192.168.1.11 192.168.0.10
```

## 3. HPS-FT060E Six-Axis Force/Torque Sensors

### 3.1 Physical connection and serial settings

Follow the manufacturer's HPS-FT060E manual for power, electrical interfaces, shielding and grounding. This project does not assume or modify the supply voltage.

| Item | Value |
|---|---|
| Baud rate | `1500000` bit/s |
| Data bits | `8` |
| Parity | Even |
| Stop bits | `1` |
| MATLAB V5 bench port | `COM9` (historical Windows example only) |
| ROS units | Force N, torque N·m |

Do not hardcode COM9 on Ubuntu. Identify stable devices:

```bash
ls -l /dev/serial/by-id/
dmesg --follow
sudo usermod -aG dialout "$USER"
```

Log out and back in after adding serial permissions. Both USB-to-serial adapters identify as `1a86` without distinct serial numbers, so they compete for `/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`. One link is normal and cannot distinguish arms. Confirmed physical topology: left `3-2`, right `5-2`. The project supplies udev rules based on physical ports.

### 3.2 Dual serial mappings and integrated acquisition

`ttyUSB0/1` can change with boot/reconnection order. Install stable names once on the Ubuntu host:

```bash
cd ~/rrt_connect
sudo bash docker/scripts/install_hps_ft_devices.sh
```

The aliases `/dev/hps_ft_left` and `/dev/hps_ft_right` may point to any ttyUSB numbers. Do not swap the two identical CH340 adapters: left must remain on port 3-2, right on 5-2. Recreate the container once after installing:

```bash
cd ~/rrt_connect
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml \
  -f docker/docker-compose.hps.yml \
  up -d --build --force-recreate melodic
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml \
  -f docker/docker-compose.hps.yml exec melodic bash
```

The container sees the live host device tree through `/host/dev` and permits CH340 device numbers `188:*`. Reconnection does not require rebuilding or changing variables; acquisition closes old ports and reconnects using stable aliases. Check devices and rebuild:

```bash
ls -l /host/dev/hps_ft_left /host/dev/hps_ft_right
/docker/scripts/sync_project.sh
/docker/scripts/build_ws.sh
source /ws/devel/setup.bash
```

Test only the two sensors:

```bash
roslaunch dual_elfin03_adaptive_compliance hps_ft060e_serial.launch \
  left_port:=/dev/hps_ft_left right_port:=/dev/hps_ft_right
```

For serial acquisition → 20 s software TARE → calibration/low-pass processing → live dual six-axis plots:

```bash
roslaunch dual_elfin03_adaptive_compliance hps_ft060e_live_test.launch
```

Keep both sensors stationary and free of external contact during the first 20 s. Mode 0 synchronizes TARE; mode 1 begins automatically after both report `tare_ready=true`. The window displays left/right Fx/Fy/Fz, Mx/My/Mz, and mode. Ctrl+C saves CSV, MAT and PNG to `/root/dual_elfin03_outputs`. The launch exclusively opens both serial ports; do not run stages 123/1234 or another serial launch simultaneously.

Kalman TARE initializes the bias center with the first valid wrench at PreGrasp, without requiring a predetermined absolute zero in vertical, horizontal or other fixed orientations. It then performs full 20 s bias/drift estimation, outlier gating and freezing. Keep tools stationary and contact-free during TARE. It compensates combined electronic bias and static gravity at that fixed orientation. Large subsequent orientation changes alter gravity direction; a frozen bias cannot replace a dynamic tool gravity model.

The launch opens two independent `1500000 8E1` ports, sends the continuous-output start command, decodes 34-byte frames using header/footer and CRC16-CCITT, and publishes only the newest valid frame per batch:

```text
/hps_ft060/left/wrench    geometry_msgs/WrenchStamped
/hps_ft060/right/wrench   geometry_msgs/WrenchStamped
```

Requirements:

- Each message contains Fx, Fy, Fz, Mx, My, Mz.
- Force in N, torque in N·m.
- Never interchange left/right topics.
- Monotonic timestamps; recommended publication frequency 250 Hz.
- External manufacturer nodes publish raw data only, without duplicating the project's 20 s software TARE and 10 Hz low-pass filter.

Stages 123/1234 start these two nodes by default. Do not launch the standalone test simultaneously. For external manufacturer nodes, add `start_hps_serial_drivers:=false` and meet the same topic contract.

### 3.3 Hardware zero

After installing tools, with both arms and sensors stationary and free of external contact, perform Hardware Zero using the manufacturer driver. The original MATLAB V5 zeroing frame is:

```text
F6 6F 03 00 00 0B F7 7D 6F F6
```

The integrated node exposes explicit zeroing services; it never automatically zeros at startup. Confirm each tool is stationary and contact-free before calling:

```bash
rosservice call /hps_ft060/left/hardware_zero
rosservice call /hps_ft060/right/hardware_zero
```

Do not write directly to serial devices using shell commands. Hardware Zero and software TARE are separate; ROS still performs synchronized 20 s Kalman TARE upon entering PreGrasp.

### 3.4 Raw topic checks

```bash
rostopic type /hps_ft060/left/wrench
rostopic type /hps_ft060/right/wrench
rostopic hz /hps_ft060/left/wrench
rostopic hz /hps_ft060/right/wrench
rostopic echo -n 1 /hps_ft060/left/wrench
rostopic echo -n 1 /hps_ft060/right/wrench
```

Verify stationary readings are finite and free of NaN/Inf. In the current installation, compression causes Fz < 0 in both sensor frames. `force_sign_left/right=-1` converts control scalar `Fg` to a positive magnitude. Six-axis plots retain signed sensor-frame Fz. Only Fg is the positive force used for contact detection and admittance. If sensor orientations change, modify the corresponding sign only in `adaptive_compliance.yaml`, not multiple nodes.

### 3.5 HPS V5 processing pipeline

```mermaid
flowchart TD
    A["Raw WrenchStamped"] --> B["Fixed tool gravity compensation"]
    B --> C["Synchronized six-axis Kalman TARE ≥ 20 s"]
    C --> D["Bias-rate stable for 2 s"]
    D --> E["Freeze bias; drift rate diagnostic only"]
    E --> F["6×6 calibration matrix + bias"]
    F --> G["Causal 10 Hz low-pass filter"]
    G --> H["Normal force Fnorm"]
    H --> I["Grasp state machine / adaptive admittance / transport"]
```

Default Fz calibration coefficient: `0.971441940531611`. All settings are under `force_sensor/hps_ft060e` in `src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml`.

| `ft_mode` | Meaning |
|---|---|
| -1 | Before PreGrasp: processor reset, safe zero output |
| 0 | Stationary PreGrasp TARE; no motion |
| 1 | Online measurement after bias freeze |

```bash
rostopic echo /dual_elfin03_grasp/ft_mode
rostopic echo /dual_elfin03/ft/left/tare_ready
rostopic echo /dual_elfin03/ft/right/tare_ready
rostopic echo /dual_elfin03/ft/left/control_valid
rostopic echo /dual_elfin03/ft/right/control_valid
rostopic hz /dual_elfin03/ft/left/raw
rostopic hz /dual_elfin03/ft/right/raw
```

Both tare_ready flags must be true to switch to mode 1; both control_valid flags must be true before leaving grasp state 0. Missing new data for more than 50 ms invalidates that side; after grasp starts, the controller stops the online sequence and logs a ROS error.

Synthetic-data self-test without hardware:

```bash
roslaunch dual_elfin03_adaptive_compliance test_hps_ft060e_processing.launch
```

Only this test launch overrides TARE to 1 s; hardware retains 20 s from YAML.

### 3.6 Sensor frequency and 250 Hz control

The latest-value mailbox has capacity one and overwrites on arrival, not an accumulating FIFO:

```text
Raw HPS callback (queue_size=1)
→ Overwrite latest six-axis wrench
→ 250 Hz timer reads latest value
→ HPS output publisher (queue_size=1)
→ Grasp subscriber (queue_size=1)
→ Current control calculation
```

- Above 250 Hz: intermediate frames between control ticks are deliberately discarded, avoiding queues and increasing age.
- At 250 Hz: normally one frame per cycle.
- Below 250 Hz: hold previous processed result temporarily; perform a Kalman measurement update only on a new frame. After `stale_timeout=0.05 s`, control_valid becomes false.
- Out-of-order nonzero ROS timestamps are rejected; zero manufacturer timestamps use local arrival order.
- `subscriber_buffer_bytes=4096` accommodates one serialized WrenchStamped plus overhead; it is not a multiframe application queue.

```yaml
force_sensor:
  hps_ft060e:
    update_rate: 250.0
    subscriber_buffer_bytes: 4096
    stale_timeout: 0.05
```

```bash
rostopic hz /hps_ft060/left/wrench
rostopic hz /hps_ft060/right/wrench
rostopic hz /dual_elfin03/ft/left/raw
rostopic hz /dual_elfin03/ft/right/raw
rostopic info /hps_ft060/left/wrench
rostopic info /dual_elfin03/ft/left/raw
```

Normalized outputs should approach 250 Hz; the controller consumes only the latest frame per 4 ms cycle. Hardware is intentionally multi-rate; do not force the approximately 1300 Hz serial rate, 250 Hz processing, and 50 Hz PushServoJ to match.

```text
HPS serial ~1300 Hz → latest-value mailbox → force/grasp control 250 Hz
                                            → streaming_reference queue 1
Dual ReadActACS 50 Hz independent read-only TCP threads → joint_states queue 1
Dual PushServoJ 50 Hz independent command TCP threads
```

| Boundary | Period / Frequency | Synchronization |
|---|---|---|
| RRT and PreGrasp→Grasp trajectory | 0.010 s / 100 Hz | Interpolation by time_from_start |
| MuJoCo physics | 0.001 s / 1000 Hz | Feedback and held torque every four steps |
| MuJoCo feedback, force processing, grasp, closed-chain | 0.004 s / 250 Hz | Same cycle |
| HPS raw serial | Measured ~1300 Hz | One-element latest-value mailbox |
| Hardware ReadActACS / PushServoJ | 0.020 s / 50 Hz | Queue one, zero-order hold, latest reference every five control cycles |
| Live CSV logging | 0.020 s / 50 Hz | Recording only |

100 Hz trajectory points are timestamped rather than indexed by control ticks; interpolation/latest-value selection uses wall-clock time, so 100→250 Hz need not be an integer ratio.

Startup rejects HPS periods other than 4 ms, unequal grasp/transport periods, MuJoCo control periods not integer multiples of physics steps, ServoJ/lookahead periods not 20 ms, and expiration thresholds too short for the specified cycles.

Two consecutive-overrun watchdogs operate during runtime:

- Grasp/transport: five consecutive cycles above 12 ms (3 × 4 ms) stop streaming references and enter stale-reference hold.
- Hardware TCP commands: three consecutive cycles above 40 ms (2 × 20 ms) close both ServoJ sessions and set streaming_ready=false. Single network spikes are logged only.

Thresholds are in `grasp.yaml/grasp_control/timing_watchdog` and `dual_hansrobot_tcp_driver.yaml/driver/timing_watchdog`. Do not relax thresholds to conceal persistent network or CPU overruns. Inspect dedicated controller network interfaces, container CPU load and measured frequencies.

Each arm has separate feedback and command TCP connections; blocking ReadActACS no longer occupies the 20 ms PushServoJ cycle. Plot CSV downsampling (~7 Hz in older recordings) is not the control frequency.

```bash
rostopic hz /joint_states
rostopic hz /dual_elfin03_controller/streaming_reference
```

## 4. Docker Setup

### 4.1 Initial build

On the host, for the machine-version repository:

```bash
cd ~/rrt_connect_machine_version/rrt_connect
export DISPLAY=${DISPLAY:-:0}
xhost +si:localuser:root

python3 docker/visual.py build --nvidia
python3 docker/visual.py vision-only --nvidia
```

For the original manual ROS workflow:

```bash
cd ~/rrt_connect
xhost +local:docker
export DISPLAY=${DISPLAY:-:0}
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml build melodic
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml up -d --force-recreate melodic
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml exec melodic bash
```

Required successful build messages:

```text
Workspace built for ROS_DISTRO=melodic
Melodic preflight passed
```

### 4.2 Daily startup

NVIDIA Toolkit does not require reconfiguration every time:

```bash
cd ~/rrt_connect
xhost +local:docker
export DISPLAY=${DISPLAY:-:0}
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml up -d melodic
```

### 4.3 Open Terminals 1/2

Each terminal in the following sections means a new host terminal executing:

```bash
cd ~/rrt_connect
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml exec melodic bash
source /opt/ros/melodic/setup.bash
source /ws/devel/setup.bash
```

After source changes, synchronize and rebuild inside a container:

```bash
/docker/scripts/sync_project.sh
/docker/scripts/build_ws.sh
source /ws/devel/setup.bash
```

## 5. Stage 1 — Initial Configuration to PreGrasp

Planning starts from the latest `/joint_states` at request time, not forced zeros. Only MuJoCo's default `initial_q` contains twelve zeros.

### 5.1 MuJoCo: automatic planning and execution

Terminal 1:

```bash
roslaunch dual_elfin03_bringup mujoco_planning_control.launch \
  show_viewer:=true \
  speed_scale:=0.30 \
  left_target_xyz:="[-0.125, 0.0, 0.065]" \
  left_target_rpy_degrees:="[0.0, 90.0, 0.0]" \
  right_target_xyz:="[0.125, 0.0, 0.065]" \
  right_target_rpy_degrees:="[0.0, -90.0, 0.0]"
```

speed_scale=0.30 multiplies velocity limits by 0.30 and acceleration limits by 0.30². Simulation can use 1.0; initial hardware tests should start at 0.10 or lower. It must be positive.

| Parameter | Meaning | Default |
|---|---|---|
| show_viewer | Show MuJoCo window | true |
| realtime_factor | Simulation wall-clock factor, not trajectory speed | 1.0 |
| initial_q | 12 initial joint angles in rad | All zeros |
| speed_scale | Planning speed scale | 1.0 |
| allowed_computation_time | Planning budget; 0 uses YAML | 0.0 |
| desired_trajectory_time | Desired duration; 0 uses YAML | 0.0 |
| maximum_execution_time | Maximum duration; 0 uses YAML | 0.0 |
| random_seed | RRT seed | 1 |

### 5.2 MuJoCo: manual target client

Terminal 1:

```bash
roslaunch dual_elfin03_bringup mujoco_planning_control.launch \
  run_single_target_test:=false show_viewer:=true
```

Terminal 2:

```bash
rosrun dual_elfin03_mujoco run_single_world_target_test.py \
  _speed_scale:=0.30 \
  _left_target_xyz:="[-0.125, 0.0, 0.065]" \
  _left_target_rpy_degrees:="[0.0, 90.0, 0.0]" \
  _right_target_xyz:="[0.125, 0.0, 0.065]" \
  _right_target_rpy_degrees:="[0.0, -90.0, 0.0]" \
  _random_seed:=1
```

### 5.3 Hardware: safe initial test

Terminal 1 starts dual TCP, planner, and actual feedback with motion disabled:

```bash
roslaunch dual_elfin03_bringup real_tcp_planning_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=false
```

Terminal 2 verifies all twelve joints and fixed order:

```bash
rostopic hz /joint_states
rostopic echo -n 1 /joint_states
```

Plan from actual feedback without executing:

```bash
rosrun dual_elfin03_mujoco run_single_world_target_test.py \
  _wait_for_torque_ready:=false \
  _speed_scale:=0.10 \
  _left_target_xyz:="[-0.125, 0.0, 0.065]" \
  _left_target_rpy_degrees:="[0.0, 90.0, 0.0]" \
  _right_target_xyz:="[0.125, 0.0, 0.065]" \
  _right_target_rpy_degrees:="[0.0, -90.0, 0.0]"
```

A trajectory is generated but the TCP driver does not call StartServo/PushServoJ. After verifying the result, stop Terminal 1 and restart with motion enabled:

```bash
roslaunch dual_elfin03_bringup real_tcp_planning_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=true
```

Run the previous target client again in Terminal 2. auto_startup=false requires the operator to power on, connect, and enable both robots; do not set true for the first bench test.

## 6. Stage 2 — PreGrasp to Grasp

### 6.1 MuJoCo: sequential stage 1 and 2 test

Terminal 1:

```bash
roslaunch dual_elfin03_bringup mujoco_pregrasp_grasp_control.launch \
  show_viewer:=true
```

Terminal 2 executes stage 1:

```bash
rosrun dual_elfin03_mujoco run_single_world_target_test.py \
  _speed_scale:=0.30
```

After the robots stop at PreGrasp, send the stage-2 action. An empty pregrasp_state uses the latest measured /joint_states:

```bash
rostopic pub -1 /plan_pregrasp_to_grasp/goal \
  dual_elfin03_msgs/PlanPregraspToGraspActionGoal \
  "{goal: {pregrasp_state: {name: [], position: []}, publish_trajectory: true}}"
```

### 6.2 Stage 2 only

MuJoCo must start at the actual PreGrasp joints. Replace the twelve placeholders with the last row of stage 1:

```bash
roslaunch dual_elfin03_bringup mujoco_pregrasp_grasp_control.launch \
  initial_q:="[q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12]"
```

Send the preceding action in Terminal 2.

Stage-2 speed retains MATLAB parameterization. Modify `src/pregrasp_grasp/config/pregrasp_grasp.yaml`:

- `planning.approachDuration`: TCP linear approach duration; increase for slower motion.
- `planning.minimumAlignmentDuration`: minimum J6 roll-alignment time.
- `planning.alignmentDurationSafetyFactor`: alignment duration safety factor.
- `planning.maximumPathIntegrationStep`: maximum path integration step.

### 6.3 Hardware

Terminal 1:

```bash
roslaunch dual_elfin03_bringup real_tcp_pregrasp_grasp_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=false
```

In Terminal 2 send the same /plan_pregrasp_to_grasp/goal for motion-disabled planning verification. Stop Terminal 1, change command_output_enabled to true, restart and resend the action only after successful verification. Stage-2 speed is governed by approachDuration and related MATLAB-equivalent parameters; velocity_scale adds a hard driver limit without changing path geometry.

## 7. Stage 3 — Grasp Pose to Target Grasping Force

### 7.1 MuJoCo: manually start the grasp controller

Terminal 1:

```bash
roslaunch dual_elfin03_bringup mujoco_adaptive_grasp_control.launch \
  show_viewer:=true auto_start:=false
```

Terminal 2:

```bash
rosservice call /dual_elfin03_grasp/start
rostopic echo /dual_elfin03_grasp/state
```

Stop online references and request low-level position hold:

```bash
rosservice call /dual_elfin03_grasp/stop
```

| State | Meaning |
|---|---|
| 0 | TARE |
| 1 | Bilateral contact search |
| 2 / 3 | Unilateral contact |
| 4 | Bilateral stabilization |
| 5 | Force ramp |
| 6 | Adaptive admittance stabilization confirmation |
| 7 | Complete |
| 99 | Fault |

Main configuration: `src/dual_elfin03_grasp/config/grasp.yaml`.

- `hold_force`: target mean normal grasp force, currently **25 N**; a balancing term suppresses left/right force differences.
- `force_ramp_duration`: duration of the five-step ramp to target force.
- `hard_force_limit`: hard safety threshold, which must exceed hold_force.
- `search_duration`, `extra_search_distance`: contact search.
- The base MATLAB/MuJoCo state machine ends search according to planned time and immediately faults on contact loss in state 5. Only the real-hardware override adds `search_completion_position_tolerance=0.001 m`, requiring the measured TCP of a non-contacting arm to reach the search endpoint, and `force_contact_recovery_time=0.50 s`, permitting short elastic rebound. The hard force limit always applies immediately.

**MATLAB/MuJoCo final tuning:**

| Parameter | Value |
|---|---|
| force_rate_gain | 1.5 |
| delta_velocity_max | 0.00045 m/s |
| update_decimation | 5 (50 Hz) |
| natural_frequency | 10 rad/s |

These values remain in base grasp.yaml for MATLAB/MuJoCo regression. Hardware `real_*.launch` loads `grasp_real_hardware_override.yaml` after base YAML, using position ServoJ with 0.02 s period and 0.02 s lookahead:

| Hardware override | Value |
|---|---|
| Force ramp duration | 6 s |
| force_rate_gain | 0.5 |
| Force-rate cutoff | 1 Hz |
| Maximum admittance closing velocity | 0.45 mm/s |
| Adaptive update rate | 10 Hz |
| damping_ratio | 2 |
| natural_frequency | Inherited 10 rad/s |
| settling_force_band | 0.5 N |
| settling_velocity_gain | 1.5e-4 m/(s·N) |
| settling_hold_duration | 0.0 s |

The near-target velocity envelope operates continuously in states 6/7. The 2026-09-27 experiment showed that the old 1 s freezing logic produced a matching 1.001 Hz relay limit cycle and was absent from MATLAB, so it was disabled. Correction velocity is now reduced continuously near the target.

The 2026-10-09 08:13 state-7 online identification trial reduced transport force-error RMSE from 2.19 N to 1.52 N. Low-frequency trends over one second accounted for 87.9% of residual error variance, and 95.6% of effective correction samples were envelope-limited. Only the envelope slope was raised by 50%; identification update rate and hard velocity cap were not increased. The target remains 25 N and final experimental F_tol is 0.5 N.

The 2026-10-09 data also showed contact relaxation prevented 2 s stabilization confirmation before the original 4.95 mm fault boundary. The real override alone increases delta_max from 5.0 mm (MATLAB/MuJoCo) to 12.0 mm, based on measured equivalent contact stiffness of approximately 2574 N/m at 06:10 on 2026-10-09 (approximately 9.4 mm to reach 25 N, allowing up to 12 mm total). State machine, confirmation duration and hard force cap are unchanged.

Hardware velocity_scale still governs stage-1 free-space motion; stage-2 contact approach has the separate cap `execution_timing.contact_approach_velocity_scale_max=0.10`. Even with velocity_scale:=0.50, PreGrasp→Grasp executes at 0.10. Hardware contact confirmation is 0.012 s (three valid 250 Hz samples), avoiding continued position-servo penetration during the previous 50 ms confirmation.

Dual controller feedback and commands are parallel between arms and use independent TCP threads. Current StartServo is `StartServo(0.02,0.02)`; persistent `dual TCP cycle overrun` requires investigating network latency, not relaxing F_tol.

Other admittance and identification parameters:

- `admittance.mass_initial`, `damping_initial`: initial admittance.
- `admittance.delta_velocity_max`: maximum additional closing velocity.
- Adaptive identification strictly retains the complete second-order MATLAB environment model:

  $$F-F_0=M_e\ddot{\delta}+B_e\dot{\delta}+K_e\delta$$

  The acceleration identification low-pass cutoff is 3 Hz. When acceleration regressors are not independently observable, freeze Me and update only Be/Ke. Identified Md/Bd take effect one 250 Hz cycle later, matching Simulink Unit Delay8/9.
- `admittance.settling_force_band`, `settling_velocity_gain`, `settling_hold_duration`: hardware-only near-target envelope in states 6/7. Keep settling_hold_duration at zero. These are not new completion criteria; the original F_tol must still hold continuously.
- `adaptive.enabled`: enable original adaptive identification. MATLAB-generated `TransportIdentificationNot` freezes final identification in state 7, so `adaptive.update_during_transport` defaults to false. For long-duration physical transport experiments only, explicitly use `adaptive_update_during_transport:=true`. This retains hardware 10 Hz updates, 1% parameter filtering and original bounds; it adds no transport stability condition and does not return state 7 to earlier states.

After modifying YAML, resynchronize and restart nodes; do not arbitrarily change parameters during motion.

The common F_tol is changed only in base grasp.yaml. Hardware-specific latency, speed and stroke margins belong only to `src/dual_elfin03_grasp/config/grasp_real_hardware_override.yaml`, not the MATLAB/MuJoCo base settings.

Runtime logs also save delta, delta_dot, adaptive mass/damping, estimated environment damping/stiffness, absolute/relative pose errors, loaded F_tol, continuous stable duration, and force/force-difference/velocity/pose gates. An independent 50 Hz ROS timer records CSV, so slow Docker/X11 refresh no longer reduces logging to about 7 Hz.

### 7.2 Physical robot interface

The integrated dual TCP and left/right HPS serial nodes require devices `/dev/hps_ft_left` and `/dev/hps_ft_right` mapped as in Section 3.2. They publish:

```text
/hps_ft060/left/wrench
/hps_ft060/right/wrench
```

Terminal 2:

```bash
roslaunch dual_elfin03_bringup real_adaptive_grasp_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  start_hps_serial_drivers:=true \
  left_hps_port:=/dev/hps_ft_left right_hps_port:=/dev/hps_ft_right \
  auto_start_grasp:=false
```

This entry does not automatically move. Verify joints, force units, sensor axes, force signs and TARE; only then use Terminal 3:

```bash
rosservice call /dual_elfin03_grasp/start
```

The entry automatically enables HPS V5 processing. At PreGrasp, hold still for 20 s TARE, perform six-axis Kalman bias/drift estimation, freeze bias, calibrate Fz, apply 10 Hz low-pass filtering, and check 50 ms data validity. Both tare_ready and control_valid must be true before leaving mode 0 for contact search. Hardware zero remains a manufacturer/explicit driver operation.

### 7.3 Live six-axis force, mode and Fg plots

Stage 3/4 MuJoCo and hardware launches default to `show_runtime_plot:=true`. From PreGrasp onwards, the window displays left/right six-axis force/torque, grasp mode, transport mode, mean Fg and target Fd. On exit, CSV, MAT and PNG are saved to `/root/dual_elfin03_outputs`.

Change the output path or disable the display without disabling logging:

```bash
roslaunch dual_elfin03_bringup real_adaptive_grasp_control.launch \
  show_runtime_plot:=false plot_output_directory:=/ws/outputs
```

Test processing without physical hardware:

```bash
roslaunch dual_elfin03_adaptive_compliance test_hps_ft060e_processing.launch
```

## 8. Continuous Execution

Use the unified online entry points from Section 1.1.

| Environment | Entry | Automatic stages |
|---|---|---|
| MuJoCo | `dual_elfin03_bringup/mujoco_stage1234.launch` | Current feedback → online PreGrasp/Grasp → stable grasp → transport |
| Hardware | `dual_elfin03_bringup/real_stage1234.launch` | Measured start → online PreGrasp/Grasp → 20 s HPS TARE → stable grasp → transport |

Both use world-frame target arguments from Section 1.1, generate two reference segments online and do not read MAT files. Use the complete commands and safety parameters in that section.

Sections 8.1 and 8.2 retain MAT replay/regression methods, which load precomputed references as in Simulink:

```text
/root/dual_elfin03_outputs/elfin3_dual_rrt_control_reference.mat
/root/dual_elfin03_outputs/elfin3_dual_pregrasp_grasp_control_reference.mat
```

These methods do not rerun RRT on every startup. The first MAT row must match the current initial pose; the hardware start service checks initial_position_tolerance and rejects mismatch. To start from a new hardware pose, replan with the stage-1 planner from latest /joint_states and generate/verify corresponding references first.

### 8.1 MuJoCo: MAT replay/regression

```text
Home / initial reference → PreGrasp → 0.30 s F/T TARE → Grasp nominal trajectory
→ Online contact search → Force ramp → Adaptive admittance → Stable grasp
```

Both MAT files above must exist in container output directory (host `rrt_connect/outputs`), contain time/q/dq/ddq, and join continuously. Generate them in stages if absent.

Terminal 1:

```bash
roslaunch dual_elfin03_bringup mujoco_pregrasp_grasp_control.launch \
  show_viewer:=true
```

Terminal 2 generates and executes initial→PreGrasp:

```bash
roslaunch dual_elfin03_planner test_single_world_target_trajectory.launch \
  create_gif:=false
```

After stopping at PreGrasp, generate and execute PreGrasp→Grasp:

```bash
roslaunch pregrasp_grasp test_pregrasp_to_grasp.launch
```

Each writes its corresponding MAT. The first is the MATLAB regression entry and uses planning YAML qPlanningStart; the second reads current /joint_states as the actual PreGrasp endpoint. If hardware differs from qPlanningStart, plan from measured feedback using the stage-1 action; never force execution of a mismatched old MAT.

Stop these launches, then run in a new Terminal 1 (stable force only):

```bash
roslaunch dual_elfin03_bringup mujoco_adaptive_grasp_control.launch \
  show_viewer:=true auto_start:=true
```

Monitor from Terminal 2:

```bash
rostopic echo /dual_elfin03_grasp/state
rostopic echo /dual_elfin03_grasp/diagnostics
rostopic echo /dual_elfin03_grasp/complete
```

Replay speed is determined by MAT time columns, not speed_scale. Replan and regenerate both files to change speed.

### 8.2 Physical robots: MAT replay/regression

After mapping both serial devices, verifying both MAT files and matching the actual starting configuration to the first row:

```bash
roslaunch dual_elfin03_bringup real_adaptive_grasp_control.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false \
  command_output_enabled:=true \
  start_hps_serial_drivers:=true \
  left_hps_port:=/dev/hps_ft_left right_hps_port:=/dev/hps_ft_right \
  auto_start_grasp:=false
```

Terminal 3 checks joint_states and both wrench topics, then:

```bash
rosservice call /dual_elfin03_grasp/start
```

Only after bench validation may auto_start_grasp:=true be used for continuous one-command execution. PushServoJ is the actual hardware position/velocity boundary; MuJoCo continues using computed torque.

| Argument | Meaning | First-test recommendation |
|---|---|---|
| left_robot_ip | Left controller | 192.168.1.11 |
| right_robot_ip | Right controller | 192.168.0.10 |
| velocity_scale | Hardware execution scale | 0.10 or lower |
| command_output_enabled | Enable dual online servo | false first, then true |
| auto_startup | Driver powers on/enables | false |
| auto_start_grasp | Automatically execute once ready | false |
| left_hps_wrench_topic | Raw left force topic | /hps_ft060/left/wrench |
| right_hps_wrench_topic | Raw right force topic | /hps_ft060/right/wrench |
| start_hps_serial_drivers | Open both serial ports internally | true for internal acquisition |
| left_hps_port | Left device | /dev/hps_ft_left |
| right_hps_port | Right device | /dev/hps_ft_right |
| show_runtime_plot | Six-axis force, mode, Fg/Fd | true |
| plot_output_directory | CSV/MAT/PNG path | /root/dual_elfin03_outputs |

The start service checks actual initial joints against the first MAT row, with default maximum difference 0.5°. It rejects mismatches rather than pulling the arms toward the old start.

## 9. Stage 4 — Closed-Chain Transport and Hybrid Force/Position Control

This stage follows the signal chain in `Copy_of_rm75_joint_control.slx` and connects directly to grasp state 7:

```mermaid
flowchart TD
    A["Multi-segment quintic object trajectory"] --> B["TransportGraspTarget: object position + delta / deltaDot / deltaDDot"]
    B --> C["Priority 1: relative closed-chain acceleration constraint"]
    C --> D["Priority 2: left master arm absolute / object transport task"]
    D --> E["Priority 3: combined joint-limit null space"]
    E --> F["Acceleration / velocity / position limiting and integration"]
```

No MoveIt or force/position selection matrix absent from MATLAB has been introduced. The force channel retains adaptive admittance; the position channel uses the object transport reference. They combine along the left/right local TCP Z axes within TransportGraspTarget. At the first cycle in state 7, the controller captures object–TCP and relative TCP relationships and the admittance displacement baseline, then takes over bumplessly from the current q/dq/ddq.

### 9.1 MuJoCo continuous test

Terminal 1:

```bash
roslaunch dual_elfin03_bringup mujoco_grasp_transport_control.launch \
  show_viewer:=true auto_start:=true realtime_factor:=1.0 transport_loop:=false
```

Terminal 2:

```bash
rostopic echo /dual_elfin03_grasp/state
rostopic echo /dual_elfin03_transport/state
rostopic echo /dual_elfin03_transport/diagnostics
rostopic echo /dual_elfin03_transport/complete
```

| Transport state | Meaning |
|---|---|
| 0 | Waiting for grasp completion |
| 1 | Closed-chain transport |
| 2 | Non-looping trajectory time ended |

At trajectory end the controller holds the final object pose and grasp force; it does not automatically release in this legacy entry. With transport_loop:=true, state remains 1 and the path repeats until manual stop or a safety fault.

### 9.2 Physical robot continuous test

Map both HPS devices, then start with robot output disabled. This also starts left/right acquisition and publishes raw wrench topics.

```bash
roslaunch dual_elfin03_bringup real_grasp_transport_control.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false \
  command_output_enabled:=false auto_start_grasp:=false \
  start_hps_serial_drivers:=true \
  left_hps_port:=/dev/hps_ft_left right_hps_port:=/dev/hps_ft_right
```

After verifying joint order, starting state, force units/direction, TARE and safety of the four-segment closed path, stop Terminal 2 and restart with command_output_enabled:=true. Terminal 3:

```bash
rosservice call /dual_elfin03_grasp/start
```

Physical hardware executes position/velocity references at the TCP boundary; MuJoCo executes computed torque. Use real_adaptive_grasp_control.launch to stop at the grasp-force stage.

**Recommended complete sequence with separate monitoring terminals:**

The same hardware launch manages serial acquisition; do not start a duplicate. Use start_hps_serial_drivers:=false only for external acquisition.

Terminal 2 — first launch the full stack without motion:

```bash
roslaunch dual_elfin03_bringup real_grasp_transport_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=false \
  auto_start_grasp:=false \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  start_hps_serial_drivers:=true \
  left_hps_port:=/dev/hps_ft_left right_hps_port:=/dev/hps_ft_right \
  show_runtime_plot:=true \
  plot_output_directory:=/root/dual_elfin03_outputs
```

Terminal 3 — verify robot and sensor data:

```bash
rostopic hz /joint_states
rostopic echo -n 1 /joint_states
rostopic hz /hps_ft060/left/wrench
rostopic hz /hps_ft060/right/wrench
rosparam get /force_sensor/hps_ft060e
rosparam get /grasp_control
rosparam get /closed_chain_transport
```

After verifying joint order, reference, scene, collisions, tools, Fz direction and units, stop Terminal 2 and restart the same command with command_output_enabled:=true. Terminal 4 starts manually:

```bash
rosservice call /dual_elfin03_grasp/start
```

No further transition commands are needed. At PreGrasp, ft_mode=0 holds for 20 s; after both TARE/validity interlocks pass, contact search begins. State 7 indicates all completion conditions, including F_tol=0.5 N, were continuously satisfied. Following MATLAB/Simulink's `state == 7 && !fault`, control transfers directly to closed-chain hybrid force/position control. No second latched gate returns transport to stage 3 based on mean force error, force difference or relative pose error.

```bash
rostopic echo /dual_elfin03_grasp/state
rostopic echo /dual_elfin03_grasp/complete
rostopic echo /dual_elfin03_transport/state
rostopic echo /dual_elfin03_transport/complete
rostopic echo /dual_elfin03/ft/left/control_valid
rostopic echo /dual_elfin03/ft/right/control_valid
```

Do not use auto_start_grasp:=true on the first physical trial. Enable only after repeated validation of manual full-cycle execution; it removes only the final service call, not safety checks.

### 9.3 Transport parameters

Transport path, requested time, Cartesian velocity/acceleration envelope, closed-chain and absolute-task gains, DLS damping, filters, and null-space parameters are in:

```text
src/dual_elfin03_closed_chain_transport/config/closed_chain_transport.yaml
```

Default four-segment closed path:

```text
[0, 0, +0.30] m → [0, -0.20, 0] m → [0, 0, -0.30] m → [0, +0.20, 0] m
```

Quintic trajectory peak constraints extend default requested durations [8, 4, 8, 4] s to [24, 16, 24, 16] s. loop:false executes once and holds; loop:true or transport_loop:=true repeats indefinitely. Cyclic operation requires zero sum of all increments, otherwise startup is rejected to avoid boundary jumps. Restart after YAML edits.

Hardware F/T interfaces and topics are in:

- `src/dual_elfin03_hybrid_force_position/config/hybrid_force_position.yaml`
- `src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml`

The latter also contains calibration, coordinate transforms, HPS Kalman estimation, frozen bias, low-pass filtering, and expiration checks. Update tool gravity, frame axes and manufacturer calibration matrices with on-site calibration results.

MuJoCo uses base YAML's 1 ms internal reference/integration substeps, original closed-chain gains and 15 Hz derivative filtering. Hardware retains priority hierarchy, hybrid formulas, trajectory, and direct state-7 takeover, but grasp_real_hardware_override.yaml uses 4 ms integration, lower task bandwidth and 2 Hz derivative filtering to suit 50 Hz ServoJ.

The measured feedback term Jdot*qdot updates only on new joint_states samples and uses their actual time interval; do not repeatedly differentiate the 50 Hz held feedback as if it were 1 ms MuJoCo data. This sampling adaptation does not change closed-chain formulas, task priorities or transition conditions. Overrides change interface-related timing and bandwidth only, without new stability gates, state rollback, ramp-in or selection matrices. Both environments use the same closed-chain relative task, absolute object-position task, and grasp-force admittance in state 7.

MATLAB/MuJoCo freeze environment identification on entering state 7; hardware defaults to the same behavior. Explicitly add adaptive_update_during_transport:=true to real_stage1234.launch to study changing contact parameters. This controls identification, whereas transport_loop:=true controls path repetition.

Object transport baseline uses [0, 0, 0.065] m from current `grasp_transport_plan_control/initial_grasp_control.m`; the old ERT snapshot [0.45, 0, 0.85] m is no longer authoritative.

## 10. Independent Tests and Diagnostics

Preflight:

```bash
/docker/scripts/preflight_melodic.sh
```

Stage-1 planning files, figures and GIF:

```bash
roslaunch dual_elfin03_planner test_single_world_target_trajectory.launch \
  create_gif:=true
```

Stage-2 planning files, figures and GIF:

```bash
roslaunch pregrasp_grasp test_pregrasp_to_grasp.launch
```

Software only; no MuJoCo, no hardware, output disabled:

```bash
roslaunch dual_elfin03_bringup planning_control.launch \
  command_output_enabled:=false
```

Common checks:

```bash
rosnode list
rostopic list
rostopic hz /joint_states
rostopic info /dual_elfin03_controller/command
rostopic info /dual_elfin03_controller/streaming_reference
rostopic echo /mujoco/left_wrench
rostopic echo /mujoco/right_wrench
rosparam get /controller
rosparam get /grasp_control
rosparam get /closed_chain_transport
rosparam get /hybrid_force_position
```

### 10.1 HPS diagnostic array

`/dual_elfin03/ft/left/diagnostics` and the corresponding right topic use `std_msgs/Float64MultiArray`.

| Index | Content |
|---|---|
| 0..5 | Six-axis estimated/frozen biases |
| 6..11 | Six-axis drift-rate diagnostics |
| 12..17 | Six-axis measurement-noise standard deviations |
| 18 | Fnorm |
| 19 | TARE progress 0..1 |
| 20 | tare_ready |
| 21 | control_valid |
| 22 | Actual elapsed TARE time, seconds |

### 10.2 Troubleshooting

| Symptom | Checks |
|---|---|
| Grasp remains in state 0 | Raw topic frequency, tare_ready, monotonic timestamps, valid sample count, bias-rate stability threshold |
| TARE completes but search does not start | Both control_valid flags must be true |
| Fz negative but Fg should be positive | Retain signed six-axis Fz; normalize only Fg using left/right force_sign in YAML |
| Constant force while stationary | Repeat Hardware Zero; check tool gravity term and mounting orientation |
| Sudden stop during grasp | Raw data interruption over 50 ms, hard force limit, joint feedback timeout; TCP fsm/robot_state/axis_errors distinguish safety stops |
| /start returns initial-state mismatch | Current /joint_states differs from the first MAT row |
| No live window | Run xhost +local:docker on host again; inspect $DISPLAY and glxinfo -B |
| Save without display | show_runtime_plot:=false; CSV/MAT still saved on exit |

### 10.3 Elfin controller safety collision monitoring

Do not confuse Pinocchio planning collision checking with controller safety collision detection. The former runs when generating a path; the latter runs independently in each Elfin controller based on joint torque and safety settings. The V5 TCP protocol has no interface to disable safety collision detection, and the project neither fabricates such commands nor automatically disables it at startup.

The Elfin software operating manual cited by the original project requires password verification in teach pendant Configuration → Safety Limits before configuring normal/reduced modes, and a risk assessment first. Lower sensitivity levels increase risk. For unwanted triggers:

1. Set actual combined end-effector payload, center of gravity, and mounting angles in each controller, accounting for flange adapter, HPS-FT060E, fixture and grasped object.
2. Confirm robot identification files match Elfin03.
3. Only authorized personnel may adjust safety settings after risk assessment with guarding and accessible emergency stops; do not replace proper payload configuration by disabling safety features.
4. Inspect TCP error diagnostics `controller={fsm, robot_state, axis_errors}`. FSM 21 indicates safety-collision stop; error 20018 alone means the current state machine rejected the command; 20021 denotes target self-collision, according to the supplied manual.

### 10.4 Output files

Compose maps host `rrt_connect/outputs` to container `/root/dual_elfin03_outputs`. Main outputs:

```text
elfin3_dual_rrt_control_reference.mat
elfin3_dual_pregrasp_grasp_control_reference.mat
dual_ft_mode_fg_YYYYMMDD_HHMMSS.csv
dual_ft_mode_fg_YYYYMMDD_HHMMSS.mat
dual_ft_mode_fg_YYYYMMDD_HHMMSS.png
```

## 11. Configuration File Index

### 11.1 Sole ROS configuration entries for T_grasp_tare and F_tol

Do not modify Python defaults, launch files or generated C++. For the current ROS runtime, edit the following YAML settings, resynchronize and restart.

| MATLAB parameter | Environment/purpose | ROS YAML key | Current value | Actual use |
|---|---|---|---|---|
| T_grasp_tare | MuJoCo/XML virtual F/T | grasp_control/tare_duration | 0.30 s | Grasp state 0 timed TARE |
| T_grasp_tare | Hardware HPS-FT060E | force_sensor/hps_ft060e/tare_duration | 20.0 s minimum | Both ready/valid interlocks after duration and continuous bias-rate stability |
| F_tol | Both environments; grasp and transport hold | grasp_control/force_tolerance | 0.5 N | abs(Fg-F_hold) in states 5/6/7 |

Files:

```text
src/dual_elfin03_grasp/config/grasp.yaml
src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml
```

Example:

```yaml
# grasp.yaml
grasp_control:
  tare_duration: 0.30       # MuJoCo/simple FT only
  force_tolerance: 0.5      # F_tol, shared by grasp and transport

# adaptive_compliance.yaml
force_sensor:
  hps_ft060e:
    tare_duration: 20.0     # Minimum hardware HPS T_grasp_tare
    tare_stability_rate_limits: [0.02, 0.02, 0.02, 0.002, 0.002, 0.002]
    tare_stability_hold_time: 2.0
```

After edits:

```bash
/docker/scripts/sync_project.sh
/docker/scripts/build_ws.sh
source /ws/devel/setup.bash
```

Restart the corresponding launch. Parameters are loaded once at controller startup; hot edits during motion are unsupported. Confirm after restart:

```bash
rosparam get /grasp_control/tare_duration
rosparam get /force_sensor/hps_ft060e/tare_duration
rosparam get /grasp_control/force_tolerance
rosparam get /grasp_control/control_period
rosparam get /grasp_control/admittance/settling_hold_duration
```

The startup log `grasp stability gate loaded` identifies actual process F_tol, continuous confirmation time, velocity thresholds and hardware near-target parameters; this is more reliable than inspecting disk YAML alone.

MATLAB reference files are not fully consistent and are not simultaneously read by ROS:

| MATLAB/generated reference | T_grasp_tare | F_tol |
|---|---|---|
| dual_arm_dynamique_pregrasp_grasp_control/initial_grasp_control.m | 0.30 s | 0.001 N |
| Corresponding generated Copy_of_rm75_joint_control_data.cpp | 0.30 s | 0.001 N |
| grasp_transport_plan_control/initial_grasp_control.m | 0.30 s | 0.1 N |
| Corresponding transport-generated Copy_of_rm75_joint_control_data.cpp | 0.30 s | 0.01 N |
| filter_sensor/.../HPS_FT060E_TimeSync_Calibrated_InitSection_V5.m | 20.0 s | Not defined |

Final experiments explicitly use force_tolerance: 0.5. Relative to transport initialization's F_tol=0.1 N, this is an intentional experimental tolerance adjustment, not an algorithm/state-machine rewrite. The 0.01 N generated transport setting and 0.001 N pregrasp–grasp setting are inconsistent historical values, not current ROS inputs. One YAML tolerance is shared across the entire pipeline, preventing a threshold change when transport begins. The hardware settling_force_band must equal it; otherwise startup reports a configuration error and rejects motion.

### 11.2 Why 250 Hz should not simply become 1000 Hz

The planning reference period is 0.01 s (100 Hz); MuJoCo dynamic integration is 0.001 s (1000 Hz); grasp outer loop is 0.004 s (250 Hz); dual-controller feedback and ServoJ are 0.02 s (50 Hz). Different layers intentionally run at different rates.

A 1000 Hz hardware grasp outer loop would reuse the same 50 Hz feedback around 20 times between samples and increase scheduling/TCP jitter. It cannot increase effective robot/sensor closed-loop bandwidth or eliminate the approximately 1 Hz contact limit cycle. Real-time subscriptions use queue_size=1 and the latest callback sample; differing frequencies do not accumulate old messages. Diagnose abnormal timing with startup frequency contracts, watchdogs and dual TCP cycle overrun logs, not by setting every period to 1000 Hz.

The following are not production parameter editing points:

- `dual_elfin03_grasp/core.py` reads tare_duration/force_tolerance and performs state transitions.
- `hps_ft060e.py` constructor default 20.0 is a code fallback; ROS supplies YAML values.
- `test_hps_ft060e_processing.launch` overrides TARE to 1.0 s only for synthetic self-tests.
- `test_hps_ft060e_processor.py` and `test_grasp_core.py` short durations/tolerances are unit-test settings.
- MATLAB `Copy_of_...`, `slprj`, `ert_rtw` and generated C++ are conversion references, not current ROS runtime inputs. Editing them does not change hardware or MuJoCo parameters.

### Configuration reference

| Component | Configuration file |
|---|---|
| RRT, IK, collision checking, trajectory velocity/acceleration | `src/dual_elfin03_planner/config/dual_arm_efin3_config.yaml` |
| PreGrasp→Grasp roll alignment and linear approach | `src/pregrasp_grasp/config/pregrasp_grasp.yaml` |
| Computed torque and joint limits | `src/dual_elfin03_trajectory_control/config/trajectory_control.yaml` |
| Dual TCP addresses, position/velocity limits and timeout | `src/hansrobot_tcp_driver/config/dual_hansrobot_tcp_driver.yaml` |
| Grasp state machine, target force and adaptive admittance | `src/dual_elfin03_grasp/config/grasp.yaml` |
| Hardware-specific grasp and transport overrides | `src/dual_elfin03_grasp/config/grasp_real_hardware_override.yaml` |
| HPS raw/normalized topics, 20 s TARE, Kalman, calibration, normal force, low-pass, validity | `src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml` |
| Multi-segment object path, looping, closed-chain/absolute tasks, DLS, filtering and limits | `src/dual_elfin03_closed_chain_transport/config/closed_chain_transport.yaml` |
| Grasp admittance–position coupling during transport and hardware F/T interface | `src/dual_elfin03_hybrid_force_position/config/hybrid_force_position.yaml` |
| MuJoCo model and virtual six-axis F/T sensors | `src/dual_elfin03_description/mujoco/dual_arm_elfin3_torque_grasp.xml` |

### 📖 MATLAB-to-ROS traceability

- [MATLAB-to-ROS traceability](docs/MATLAB_TO_ROS_TRACEABILITY.md)
- [PreGrasp–Grasp conversion traceability](docs/PREGRASP_GRASP_CONVERSION_TRACEABILITY.md)
- [Adaptive grasp control traceability](docs/ADAPTIVE_GRASP_CONTROL_TRACEABILITY.md)
- [Grasp and transport conversion traceability](docs/GRASP_TRANSPORT_CONVERSION_TRACEABILITY.md)
- [HPS FT060E processing traceability](docs/HPS_FT060E_PROCESSING_TRACEABILITY.md)

---

<div align="center">

**🤖 Dual-Arm Robotics | 👁️ RGB-D Perception | 🧠 Adaptive Control | 🔗 Closed-Chain Manipulation**

From visual object pose to coordinated grasping and physical cooperative transport.

</div>
