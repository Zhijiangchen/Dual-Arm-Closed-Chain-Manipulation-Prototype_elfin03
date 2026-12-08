# 双 Elfin03 规划与控制操作手册

本文只列出当前工程真实存在的节点、参数和命令。工程使用 ROS1 Melodic、
Pinocchio/HPP-FCL 和自研规划/控制算法，不使用 MoveIt。

新增视觉与整流程循环入口见 [视觉抓取部署说明](src/rrt_visual_grasp/README.md)：
D415/本地 FoundationPose → 每轮 20 秒位姿平均 → 预抓取／抓取 → 原闭链运输 →
各 TCP 反向退离 10 cm → RRT 回启动关节姿态。保留手动 XYZ/RPY 和旧运输循环；
新增 `target_source`、`finish_cycle`、`project_loop` 参数，默认仍走原手动流程。

仅视觉识别/抓取一次、搬运指定次数再退离回位：在 `docker/visual.py run` 后传入
`transport_loop:=false transport_cycle_count:=5 finish_cycle:=true project_loop:=false`。
`transport_cycle_count` 是完整搬运路径的总次数（默认 1），不是单个路径段的次数。
次数大于 1 时要求 `delta_position_columns` 各行之和为零，避免重复边界跳变；
例如上升 0.30 m、下降 0.25 m 的路径不满足此要求。期间持续夹持，不重新采样或对齐。
最后一遍完成且实测运动稳定后，沿用放置终点已受支撑的前提，解除夹持、退离 10 cm、回初始姿态。
原 `transport_loop:=true` 仍表示无限循环，不可同时指定大于 1 的有限次数。

视觉和手动模式每轮均执行原有第二阶段：到达预抓取点后，仅转动左右 J6 做工具滚转对齐，
再沿各自 TCP 局部 +Z 接近抓取。当前 `pregrasp_grasp.yaml` 中
`worldXAxis: [0, 1, 0]` 表示将 TCP 局部 X 对准世界 +Y 在工具 XY 平面上的投影。
视觉模式不再跳过此步骤；这不是重新标定相机，也不改变手眼矩阵。
运输后的 10 cm 退离仍保留当前姿态，不执行 J6 对齐。

实机运输参考保持本轮运输入口的 TCP 姿态，仅改变物体 XYZ；这不等于实际姿态不会漂移。
实机覆盖配置现在启用 `maximum_orientation_drift_degrees: 5.0` 和
`stop_on_joint_limit: true`：测得任一 TCP 相对运输入口偏转超过 5°即进入故障，
关节实测值或候选指令触及规划安全限位时拒绝继续运输，不再截到硬限位后继续积分。
沿用现有故障停发指令及驱动超时处理，不能保证物体在停止前绝不接触桌面。
`Transport entry` 记录本轮初始关节角和固定姿态，`Transport tracking` 每两秒记录
左右姿态偏差和实测关节角；故障保留具体原因，禁止自动重启。
这是对姿态漂移和限位截断的保护与诊断，尚未完成用户所报左腕旋转的实机根因验证。

退离前的物体障碍物使用运输控制器在实际接触完成、进入运输时捕获的抓取关系，
结合运输末端实测关节角更新，并扣除运输期间的柔顺夹持增量。
不再将规划抓取点与实际接触点的偏差算作物体移动；视觉模式沿用该轮视觉场景，
后续不重新采样。退离仍只允许左右夹爪与物体接触，力传感器、腕部和桌面碰撞仍检查。
规划退离前会记录 `/dual_elfin03_cycle/placement_snapshot`，包含运输基准、实测关节角、
源场景、放置场景和右臂推算的物体位姿，可在 ROS 容器中执行
`rosparam get /dual_elfin03_cycle/placement_snapshot` 核查（需 ROS master 仍在运行）。
本次 Python 代码更新需要在 Ubuntu 宿主机重新执行 `python3 docker/visual.py build --nvidia`，
然后重新启动会话；只进入旧容器不会更新 `/ws/src`。

### 视觉与 ROS 的统一 Docker 部署（2026-11-08 更新）

**当前默认使用本地 FoundationPose，不再询问矩池云 SSH。** 在运行 Docker 的 Ubuntu 主机上，
先把完整 `box6d` 目录（包含 `envs/foundationpose_env.tar.gz`、`FoundationPose/`、
`datasets/box_d415/`）复制到本地，例如 `$HOME/box6d`。Windows 上的
`C:\Users\77525\Desktop\box6d` 不会自动出现在 Ubuntu 容器中。首次启动时，
`local_pose` 容器把归档解包到 Docker 命名卷，后续启动复用该卷；模型和代码从
`BOX6D_PATH` 挂载。归档无需传入镜像构建上下文。
归档中的 `nvdiffrast` CUDA 扩展可能是为云端 GPU 编译的；首次 `check` 会利用
`box6d/nvdiffrast-main` 源码按本机 GPU 架构重新编译，并实际创建 CUDA 光栅器验证。
首次检查因此可能明显慢于后续启动。
RTX 2060 6 GB 默认将精修和评分推理批量设为 16，以降低首轮 252 个姿态的显存峰值；
可在启动前设置 `FOUNDATIONPOSE_BATCH_SIZE=8` 进一步降低峰值，但推理会更慢，
分批评分的选择结果也可能与云端一次评分不同。首次启动会在 Ubuntu 的 `box6d`
对应源码旁保存 `.rrt-original` 备份。

```bash
cd ~/rrt_connect_machine_version/rrt_connect
export BOX6D_PATH="$HOME/box6d"
export DISPLAY=${DISPLAY:-:0}
xhost +si:localuser:root
python3 docker/visual.py build --nvidia
python3 docker/visual.py check --nvidia
python3 docker/visual.py vision-only --nvidia
```

默认流程依次启动本地 GPU 位姿服务、D415 分割容器和 Melodic ROS 容器。
`run` 的机器人参数保持原样；例如 `transport_cycle_count:=5` 的有限运输循环仍可使用。
需要旧矩池云流程时显式传 `--cloud`。本地模式要求 Ubuntu NVIDIA 驱动、
NVIDIA Container Toolkit 与可用 GPU；`--nvidia` 继续为 Melodic 启用原 GPU 配置，
本地位姿容器本身始终申请 GPU。此处只完成静态集成，需在 Ubuntu 上验证镜像构建、
归档解包和 D415 实机推理。

视觉运行环境现已加入本项目 Docker 配置。**不需要宿主机虚拟环境，不需要宿主机安装
PyTorch、RealSense、Ultralytics 或 ROS。** 宿主机仅需 Linux、Docker Engine、Compose V2、
系统自带 Python 3（3.8+）、USB 连接的 D415，以及本手册既有的网络／HPS／X11 设置。

| 同一 Compose 项目的服务 | 环境与职责 |
|---|---|
| `melodic` | 保留原 Melodic/Python 2 镜像；视觉 ROS 节点、RRT、抓取与运输控制 |
| `vision` | Python 3.11；D415、分割模型和本地位姿请求；`--cloud` 时使用 SSH 隧道 |
| `local_pose` | CUDA 容器；首次解包本地 FoundationPose 环境归档并运行位姿服务 |

两容器通过 `/visual_data/<本次会话>/latest_pose.json` 共享原子更新的位姿；对应宿主机
`outputs/visual_grasp/<本次会话>/latest_pose.json`。每次启动使用新目录，旧会话文件不复用。
`docker-compose.vision.yml` 配置 USB/V4L2 访问、共享目录与 SSH known_hosts 持久卷，
不使用 privileged 模式，也不把 Docker socket 交给视觉容器。

在 Ubuntu 的 **rrt_connect 仓库根目录**执行：

```bash
# 首次或代码/依赖更新后：构建三个镜像；ROS 消息编译也在构建中完成。
python3 docker/visual.py build

# 检查 ROS、分割模型、D415 采集及本地 FoundationPose 环境和 GPU。
python3 docker/visual.py check

# 只运行视觉和 ROS 位姿发布，不启动机械臂驱动。
python3 docker/visual.py vision-only
```

构建时会执行 `pip check`、实际模型加载和 CPU 推理，失败会中止构建；已解析的依赖版本
保存于视觉镜像 `/opt/vision-resolved-requirements.txt`。本地分割默认使用 CPU，FoundationPose
使用 Ubuntu 主机的 NVIDIA GPU。`--nvidia` 为原 ROS/MuJoCo 容器启用 NVIDIA overlay；
`local_pose` 无论是否传此参数都要求 GPU。

若旧版预检后出现 `Permission denied: .../outputs/visual_grasp/session.lock`，是 Docker
首次挂载时以 root 创建了输出目录。新版启动器在容器运行前由宿主机创建目录并检查写权限。
已有目录在停止视觉会话后，从仓库根目录执行以下一次性修复（仅修改共享输出目录本身和锁文件，保留旧采集数据）：

```bash
sudo chown "$(id -u):$(id -g)" outputs/visual_grasp
if [ -e outputs/visual_grasp/session.lock ]; then
  sudo chown "$(id -u):$(id -g)" outputs/visual_grasp/session.lock
fi
python3 docker/visual.py vision-only --nvidia
```

此修复不需要重建镜像；日常使用普通用户运行启动器，不使用 `sudo python3`。
2026-11-09 用户提供的 Ubuntu 日志已确认两个镜像构建、Melodic 预检、CPU 分割推理和
D415 对齐 RGB-D 采集通过；该日志尚未验证 SSH 云端推理或机械臂整流程。

实时画面默认开启：左侧为当前分割，右侧为本地位姿服务返回的叠加图、几何中心毫米坐标和
该结果的采集年龄；推理期间继续采集和显示。`R` 使下一次请求重新初始化，`Q`/Esc
或关闭窗口会退出视觉进程，启动器随后停止本次 ROS 会话。没有桌面时使用 `--no-display`。
单目标与类别检查保持不变，云端没有返回叠加图时右侧使用空白背景，不伪造位姿图。

每轮视觉只提供一次目标：默认 `pause_capture_after_sample: true`，20 秒窗口结束后停止
相机采集、分割、云端请求与画面刷新（窗口关闭），等待在途请求结束并确认暂停后才返回 READY。
后续规划/抓取/运输/退离/回位使用这次固定目标；下一轮采样服务自动恢复视觉。
此时本地位姿服务和视觉容器仍存活等待下一轮，不参与运动判断，也不会持续更新目标。
`vision-only` 手动调用采样服务同样会暂停；再次调用会恢复。暂停无法确认时不启动规划。

采样结束会输出 `Visual sampling diagnostics`，并在反馈中附带 `sampling_diagnostics`。
`accepted_count` 是有效独立帧数；`unmet_conditions` 列出数量、窗口前后覆盖或末帧新鲜度
未满足的条件。`first_observation_counts` 按采集时间戳统计首次读取的结果，
`repeat_reads` 单独统计同一时间戳的重复轮询，不代表额外失败帧。
`return_latency_seconds` 是本地接收时间减采集时间（包含推理和传输），
`first_observation_age_seconds` 是 ROS 首次读取时的数据年龄。
诊断只统计 ROS 读取到的记录，不等同于全部云端请求；20 秒、至少 5 帧及现有阈值不变。

视觉恢复采样现在以本次请求之后首个合格新帧的采集时间建立窗口，并计入该帧。
时间/数量/覆盖不合格时重新建立独立窗口，`sampling_max_attempts: 3` 表示总共最多尝试
三次（含第一次），每次等待合格首帧最多 120 秒；日志反馈 `RETRYING` 显示进度。
整流程在采样服务返回前不进入下一轮规划，回位后的保持控制继续运行。
重试不混用旧窗口数据，不放宽新鲜度、位姿稳定性或手眼一致性检查；后两类失败仍直接报错。
暂停采集和计算完成后再次检查最新采样年龄，过期时不发布本轮目标。持续故障或重试耗尽
仍会结束流程，有限重试不能保证网络/云端永不出错。本次修改需同步代码并重建 ROS 镜像。

视觉模式按更正后的摆放使用宽131×深124×高151 mm（131×151 mm 面朝相机），并在 20 秒平均前执行保持中心的
180° 对称朝向匹配、CAD 到语义物体坐标转换。手动模式的 130 mm 立方体配置保持不变。
云端原始叠加图可能仍出现等价轴翻转；ROS 目标使用归一化后的坐标，反馈包含
`symmetry_corrections`、`maximum_center_deviation_m` 和旋转偏差供核查。

更新包含 X11 显示库后，在 Ubuntu 宿主机仓库根目录执行：

```bash
export DISPLAY=${DISPLAY:-:0}
xhost +si:localuser:root
python3 docker/visual.py build --nvidia
python3 docker/visual.py vision-only --nvidia
```

每次会话的 `outputs/visual_grasp/<会话>/pose_history.jsonl` 保留云端位姿响应（不含大图），
`latest_overlay.jpg` 保留最近的有效叠加图。历史日志持续追加，按会话归档。
在另一宿主机终端，用本次打印的视觉容器名和会话编号比较最近 20 秒：

```bash
docker exec rrt_vision_<会话> python /opt/rrt_visual_grasp/scripts/analyze_pose_history.py /visual_data/<会话>/pose_history.jsonl
```

报告分别列出 `geometric_center` 与 `cad_origin` 的位置偏差；这是诊断统计，不代替 ROS
采样窗口检查，也不修改原有旋转/位置阈值。开发机仅完成自动化测试，X11 实际显示待 Ubuntu 验证。

完整运行一次：

```bash
python3 docker/visual.py run \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true transport_loop:=false project_loop:=false speed_scale:=1.0
```

程序在终端询问 SSH 地址、端口、用户名、密码；首次连接显示主机指纹供核对，确认后保存公钥，
不会保存密码。云端需保留原来的 `/mnt/box6d/FoundationPose/live_pose_server.py`、模型和
`foundationpose` 环境。启动器先等待本轮新鲜且质量通过的视觉结果，再启动 ROS 容器中的
`real_stage1234.launch target_source:=vision finish_cycle:=true`。默认首次等待超时为 600 秒，
可用 `--startup-timeout` 调整；20 秒位姿平均由 ROS 在之后每轮重新采样。

`project_loop:=true` 开启整流程循环。`auto_startup:=false` 仍保留原控制箱上电／使能要求。
启动器创建名为 `rrt_vision_<会话>` 和 `rrt_ros_<会话>` 的本次运行容器，启动时打印实际名称。
**不要同时运行另一套机械臂驱动或占用 D415 的程序。** Ctrl+C、采集进程退出或 ROS 退出时，
启动器会停止本次两个容器；不会对整个 Compose 项目执行 `down` 或停止其他容器。
ROS 容器运行期间，在另一终端可用 `docker exec -it <打印的ROS容器名> /entrypoint.sh bash`
进入已加载工作区的 shell，再执行 `rostopic echo /visual_grasp/feedback` 等检查。

完整参数、手动模式和坐标约定见[视觉说明](src/rrt_visual_grasp/README.md)。现有手动模式仍使用
原 Docker/roslaunch 命令。配置已补齐不等于现场验收：当前开发机没有 Docker CLI、D415 或
目标 ROS 运行环境，未在此执行镜像构建与真机全链路；目标 Ubuntu 必须执行上面的 build/check。
标定一致性与物体几何的既有待核对事项仍保留，见[验证记录](docs/VISUAL_CYCLE_VALIDATION.md)。

固定关节顺序：

```text
[l_elfin_joint1 ... l_elfin_joint6,
 r_elfin_joint1 ... r_elfin_joint6]
```

## 0. 先读：系统边界与推荐顺序

当前工程已经接通以下控制链：

```text
当前双臂关节反馈
→ 自研 IK/RRT/碰撞检查/轨迹参数化
→ PreGrasp
→ 双臂调平与直线接近 Grasp
→ HPS-FT060E 20 s TARE（实机）/XML 虚拟力传感器（MuJoCo）
→ 接触搜索
→ 五段抓取力渐增
→ 自适应柔顺导纳稳定
→ 闭链运输
→ 运输中的抓取力/位置混合控制
```

没有使用 MoveIt。MuJoCo 使用计算力矩控制；实机使用两台控制箱 TCP
`PushServoJ` 位置/速度接口。实机的 HPS-FT060E 软件处理已经完成，但传感器原始
串口采集仍由厂商驱动负责。仓库的实机力处理入口是两路标准
`geometry_msgs/WrenchStamped`，不是直接打开串口。

第一次测试必须依次完成：

1. Docker、X11、NVIDIA 和工作空间预检；
2. MuJoCo 分阶段测试；
3. MuJoCo 连续抓取与运输测试；
4. 实机双臂只读通信；
5. HPS-FT060E 原始数据、单位、轴向和硬件清零检查；
6. 实机 `command_output_enabled:=false` 全栈预检；
7. 低速执行阶段一、阶段二；
8. 最后执行抓取力与闭链运输。

`rosservice call /dual_elfin03_grasp/stop` 只是停止在线参考并让底层保持，不是安全级
急停。出现机械干涉、异常力或通信失控时，应使用控制箱/现场急停。

## 1. 当前各阶段状态

| 阶段 | MuJoCo | 实机 | 当前入口 |
|---|---|---|---|
| 初始实测姿态 → PreGrasp | 可执行，计算力矩 | 可执行，双 TCP 位置/速度参考 | `mujoco_planning_control.launch` / `real_tcp_planning_control.launch` |
| PreGrasp → Grasp 位置 | 可执行，计算力矩 | 可执行，双 TCP 位置/速度参考 | `mujoco_pregrasp_grasp_control.launch` / `real_tcp_pregrasp_grasp_control.launch` |
| Grasp → 目标抓取力 | 可执行，计算力矩 | TCP边界和 HPS V5 处理已接好；仍需 HPS-FT060E 原始话题驱动 | `mujoco_adaptive_grasp_control.launch` / `real_adaptive_grasp_control.launch` |
| 抓取稳定 → 闭链运输 | 可执行，计算力矩 | 可执行，双 TCP 位置/速度参考 | `mujoco_grasp_transport_control.launch` / `real_grasp_transport_control.launch` |
| 运输中的力/位混合 | 可执行，保留抓取导纳 | HPS-FT060E V5 处理持续生效 | 同上；到 state 7 自动无扰切换 |

快速选择入口：

| 要做什么 | 终端 1 | 终端 2/3 |
|---|---|---|
| MuJoCo：初始→PreGrasp | 启动 `mujoco_planning_control.launch` | 自动模式不需要；分步模式运行目标客户端 |
| MuJoCo：PreGrasp→Grasp | 启动 `mujoco_pregrasp_grasp_control.launch` | 先发阶段一目标，再发阶段二 Action |
| MuJoCo：整段到抓取力 | 启动 `mujoco_adaptive_grasp_control.launch` | 只需监视状态 |
| 实机：初始→PreGrasp | 启动 `real_tcp_planning_control.launch` | 发送世界目标 |
| 实机：PreGrasp→Grasp | 启动 `real_tcp_pregrasp_grasp_control.launch` | 发送阶段二 Action |
| 实机：整段到抓取力 | 映射双 HPS 串口并启动 `real_adaptive_grasp_control.launch` | 内置采集节点自动发布左右原始力；检查后调用抓取启动服务 |
| MuJoCo：整段含闭链运输 | 启动 `mujoco_grasp_transport_control.launch` | 监视抓取和运输状态 |
| 实机：整段含闭链运输 | 映射双 HPS 串口并启动 `real_grasp_transport_control.launch` | 内置采集节点自动发布左右原始力；检查后调用抓取启动服务 |

### 1.1 阶段 12 / 123 / 1234 一键连续入口

三个入口都自动执行阶段衔接，不需要再手工发布轨迹、Action goal 或调用抓取启动
service。以下六个主入口不读取 MAT：节点先读取最新 `/joint_states` 作为初始姿态，
用输入的左右 TCP 世界目标在线执行自研 IK/RRT/碰撞检查/轨迹参数化，再把阶段 1
选中的 PreGrasp 关节状态直接传给 MATLAB 对应的阶段 2 规划。两段规划成功后才交给
同一控制链执行：

在线入口采用“先完成两段规划、再开始运动”的原子执行方式。因此日志只出现
`Stage-1 ... 规划成功`、随后仍显示 `Stage-2 ... 20%` 时，MuJoCo 双臂保持静止是
正常的；必须等阶段 2 返回成功并看到 `online Stage-12 executing` 或
`online stage123/1234 references delivered` 后才会运动。不要在阶段 2 计算期间手动
中断进程。

```text
阶段1：初始位置 → PreGrasp
阶段2：PreGrasp → Grasp位置
阶段3：接触搜索 → 抓取力稳定
阶段4：闭链运输与力/位混合控制
```

当前安装合同为：`l_elfin_base_link=[-0.7,0,0] m`、
`r_elfin_base_link=[0.7,0,0] m`，两者 `rpy=[0,0,0]`。下面命令中的左右
`target_xyz/rpy` 是阶段 1 的 **PreGrasp TCP 世界位姿**，不是阶段 2 结束时的
Grasp 位姿。当前名义接近为 `approachDistance=0.060 m`、
`approachDuration=2.0 s`；进入力控接触搜索后，每臂最多再前进 `0.025 m`，
搜索时间 `12.5 s`。任一侧检测到接触后该侧停止搜索，并由抓取状态机继续处理。
阶段 12 不运行接触搜索，只执行名义 60 mm。每次规划现在都会打印 `Planner model mounts`、
`Stage-2 model endpoint` 和 `Stage-2 model axes`；实机首次验证时必须先确认这些值，
再比较实际末端位置。若模型输出正确而卷尺结果不同，说明实机安装基坐标、关节零位/
方向或工具固定变换尚未与 URDF 标定一致，不能通过继续修改目标点来掩盖。
这里以当前 ROS URDF 为几何权威：MATLAB 目录内归档 URDF 仍是左 `+0.6 m`、右
`-0.6 m`，与您后来确认的实机安装不同，因此该项是明确保留的几何差异，不应由
参数同步脚本自动改回。除这一安装差异、Python 零基索引、Pinocchio 碰撞/运动学边界
以及 ROS/TCP/HPS 接口参数外，规划 YAML 的 280 个可直接同名比较叶参数已与当前
`dual_arm_efin3_config.m` 运行结果核对。

MuJoCo：

```bash
# 阶段12：执行到Grasp位置并保持，不进入力控制
roslaunch dual_elfin03_bringup mujoco_stage12.launch \
  show_viewer:=true realtime_factor:=1.0 \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  left_target_rpy_degrees:="[0.0,90.0,0.0]" \
  right_target_xyz:="[0.125,0.0,0.065]" \
  right_target_rpy_degrees:="[0.0,-90.0,0.0]" speed_scale:=1.0

# 阶段123：执行到目标抓取力并保持，不运输
roslaunch dual_elfin03_bringup mujoco_stage123.launch \
  show_viewer:=true realtime_factor:=1.0 show_runtime_plot:=true \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0

# 阶段1234：执行完整抓取和闭链运输
roslaunch dual_elfin03_bringup mujoco_stage1234.launch \
  show_viewer:=true realtime_factor:=1.0 show_runtime_plot:=true transport_loop:=false \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0
```

实机首次运动前仍应先按后文章节以 `command_output_enabled:=false` 完成检查。确认后，
一条命令连续执行：

```bash
# 阶段12：初始位置→PreGrasp→Grasp位置，然后保持
roslaunch dual_elfin03_bringup real_stage12.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  left_target_rpy_degrees:="[0.0,90.0,0.0]" \
  right_target_xyz:="[0.125,0.0,0.065]" \
  right_target_rpy_degrees:="[0.0,-90.0,0.0]" speed_scale:=1.0

# 阶段123：再继续HPS TARE、接触搜索和目标抓取力，不运输
roslaunch dual_elfin03_bringup real_stage123.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0

# 阶段1234：完整抓取后自动切换闭链运输
roslaunch dual_elfin03_bringup real_stage1234.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true transport_loop:=false \
  left_target_xyz:="[-0.125,0.0,0.065]" \
  right_target_xyz:="[0.125,0.0,0.065]" speed_scale:=1.0
```

阶段 12 完成标志：

```bash
rostopic echo /dual_elfin03_online/complete
```

阶段 123/1234 实机会自动启动项目内置的左右 HPS 串口采集节点和抓取序列；前提是
启动容器时已经通过 `docker-compose.hps.yml` 映射两个串口。若使用外部厂家节点，
设置 `start_hps_serial_drivers:=false`，并由外部节点发布同名左右原始话题。
阶段 1 的起点始终是启动时读取的实测关节角，不要求机械臂回到十二轴全零。
`speed_scale` 作用于阶段 1 的规划时间参数化，建议实机在线入口保持 `1.0`；
`velocity_scale` 是实际执行速度比例。阶段123/1234与阶段12相同，比较规划轨迹的
实际最大 `dq` 和 `1.57×velocity_scale`，只采用满足硬件速度上限所需的最小统一
时间倍率；保持关节路径和0.01 s控制采样周期不变，自动扩展Stage-1/Stage-2点数并
同步缩放 `dq/ddq`。20 s HPS TARE使用真实墙钟时间，不随速度比例缩放。阶段 1 的异步到达仍只由规划 YAML 的
`trajectory.arrivalLeadArm/arrivalLeadTime` 决定，本次没有修改其当前值。

实机阶段123/1234还有启动握手：抓取控制器先持续发布规划首点，双臂
`StartServo` 均成功后驱动发布 `/dual_elfin03_driver/streaming_ready=true`，此时控制器
才从 `t=0` 推进参考。这样规划期间读取的当前关节角不会因Servo握手耗时而被误判为
流式起点不一致。任一Servo会话中断时ready立即变为false并停止上层序列。

MAT 回放仅作为回归/复现实验的备选入口，文件名明确带 `_mat_replay`：

```bash
# MuJoCo 备选：12 / 123 / 1234
roslaunch dual_elfin03_bringup mujoco_stage12_mat_replay.launch
roslaunch dual_elfin03_bringup mujoco_stage123_mat_replay.launch
roslaunch dual_elfin03_bringup mujoco_stage1234_mat_replay.launch

# 实机备选（先用 false 预检，再改 true）
roslaunch dual_elfin03_bringup real_stage12_mat_replay.launch command_output_enabled:=false
roslaunch dual_elfin03_bringup real_stage123_mat_replay.launch command_output_enabled:=false
roslaunch dual_elfin03_bringup real_stage1234_mat_replay.launch command_output_enabled:=false
```

只有这六个 `_mat_replay` 入口读取
`grasp_control.home_to_pregrasp_file/pregrasp_to_grasp_file`。在线六入口不会读取 MAT，
也不会生成或依赖 MAT 文件。

控制边界按硬件能力明确分开：MuJoCo继续运行原 MATLAB 计算力矩控制；实机使用
两台控制箱提供的 `PushServoJ`，直接执行同一规划/自适应导纳层产生的 `q/dq`
参考。实机节点发布合并后的12轴 `/joint_states`，把固定关节顺序拆成左右各6轴，
并在唯一的硬件边界把弧度转换为角度。它不把力矩伪装成位置命令。驱动还会检查
轨迹起点、关节位置范围、最大速度增量、在线参考超时和最大跟踪误差；任一越界会
停止两个在线伺服会话。

实机驱动接收整段规划轨迹后，会以
`velocity_scale × driver.velocity_limits` 为真实出口速度上限计算一个统一时间倍率。
只拉伸时间并按同一倍率缩放 `dq`，十二轴路径、双臂相对时序和异步到达关系均不变。
日志中的 `hardware time scale` 是实际采用的倍率。`StartServo` 的
`sdk_lookahead_time=0.02 s` 与 50 Hz `PushServoJ` 周期一致。厂家资料说明该前瞻
属于位置低通平滑，增大会同时增大实际位置相对命令的滞后；不能把它恢复为旧的
`0.20 s`，否则刚性接触下会在约 0.5 Hz 形成力闭环极限环。历史命令队列仍用于
跟随误差补偿：实测位置与前瞻延迟后的参考比较，而不是与最新发送点比较。节点
启动日志会打印实际 `ServoJ period` 和 `lookahead`，两者都应为 `0.020 s`。
轨迹时间结束后驱动持续保持最终目标，实机
反馈进入 `goal_position_tolerance` 后发布
`/dual_elfin03_driver/trajectory_complete=true`；`real_stage12.launch` 等待这个反馈
再宣布阶段12完成，而不是仅依靠原轨迹时长估计。

上段是阶段12的整段轨迹接口。阶段123/1234使用流式接口，但采用相同的速度约束：
上层在发布前完成固定周期重采样，并通过`streaming_ready`与物理Servo时钟对齐。

## 2. 两台实机网络

已经确认的控制箱地址：

```text
左臂：192.168.1.11
右臂：192.168.0.10
运动端口：10003
XML-RPC 状态端口：20000
```

两个地址在不同 `/24` 网段。推荐使用两个独立有线网卡：

```bash
# 左臂网卡示例
sudo ip addr flush dev enp3s0
sudo ip addr add 192.168.1.20/24 dev enp3s0
sudo ip link set enp3s0 up

# 右臂网卡示例
sudo ip addr flush dev enp4s0
sudo ip addr add 192.168.0.20/24 dev enp4s0
sudo ip link set enp4s0 up
```

如果只有一个网卡连接交换机，可以在同一网卡配置两个地址：

```bash
sudo ip addr add 192.168.1.20/24 dev enp3s0
sudo ip addr add 192.168.0.20/24 dev enp3s0
ip route
```

只读通信检查（不会发送运动命令）：

```bash
ping -c 3 192.168.1.11
ping -c 3 192.168.0.10
nc -vz 192.168.1.11 10003
nc -vz 192.168.0.10 10003
curl --max-time 3 http://192.168.1.11:20000
curl --max-time 3 http://192.168.0.10:20000
```

容器内检查：

```bash
/docker/scripts/check_real_robot_runtime.sh 192.168.1.11 192.168.0.10
```

## 3. HPS-FT060E 六维力传感器连接与处理

### 3.1 物理连接和串口条件

传感器供电、电气接口和屏蔽接地必须按 HPS-FT060E 厂家手册执行，本工程不假设或
改变传感器供电电压。原 MATLAB V5 台架程序使用的通信条件为：

| 项目 | 数值 |
|---|---|
| 波特率 | `1500000` bit/s |
| 数据位 | `8` |
| 校验 | 偶校验 `Even` |
| 停止位 | `1` |
| MATLAB 测试端口 | `COM9`，仅为当时 Windows 示例 |
| ROS 输入单位 | 力 `N`、力矩 `N·m` |

Ubuntu 上不要写死 `COM9`。连接左右传感器后先确认稳定设备名：

```bash
ls -l /dev/serial/by-id/
dmesg --follow
```

串口用户权限只需配置一次，执行后注销并重新登录：

```bash
sudo usermod -aG dialout "$USER"
```

现场两个USB转串口均使用 `1a86` 身份且没有不同的唯一序列号，因此会竞争同一个
`/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`；`by-id` 目录中只能看到一条
链接是正常的，不能用它区分左右。当前确认的物理USB拓扑为：左侧 `3-2`，右侧
`5-2`。项目提供按物理端口生成稳定名称的udev规则。

### 3.2 双串口映射与内置采集节点

`ttyUSB0/1` 会随启动和插拔顺序变化，不能作为左右身份。项目固定使用物理USB
拓扑：左臂 `3-2`、右臂 `5-2`。在Ubuntu宿主机只执行一次安装：

```bash
cd ~/rrt_connect
sudo bash docker/scripts/install_hps_ft_devices.sh
```

别名最终指向哪个 `ttyUSB` 都是正常的，程序只使用 `/dev/hps_ft_left` 和
`/dev/hps_ft_right`。两个CH340没有不同的序列号，因此左右插头不能互换：左传感器
始终插物理口 `3-2`，右传感器始终插物理口 `5-2`。安装后只需重建一次容器：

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

容器通过 `/host/dev` 观察宿主机的实时设备树，并允许 CH340 的 `188:*` 设备号。
以后拔插后无需重建容器、无需重新设置变量；采集节点会关闭旧串口并按稳定别名自动
重连。容器中确认设备和构建：

```bash
ls -l /host/dev/hps_ft_left /host/dev/hps_ft_right
/docker/scripts/sync_project.sh
/docker/scripts/build_ws.sh
source /ws/devel/setup.bash
```

只测试两个传感器时，启动内置串口节点：

```bash
roslaunch dual_elfin03_adaptive_compliance hps_ft060e_serial.launch \
  left_port:=/dev/hps_ft_left right_port:=/dev/hps_ft_right
```

若要用一条命令测试“左右串口采集 → 20 s 软件 TARE → 标定/低通处理 →
双六维力实时图”，执行：

```bash
roslaunch dual_elfin03_adaptive_compliance hps_ft060e_live_test.launch
```

启动后的前 20 s 保持两个传感器静止且无外部接触；节点以 mode 0 完成左右同步
TARE，双方 `tare_ready=true` 后自动切换 mode 1。窗口连续显示左右 Fx/Fy/Fz、
Mx/My/Mz 和模式变化。按 `Ctrl+C` 后数据保存在
`/root/dual_elfin03_outputs` 的 CSV、MAT 和 PNG 文件中。此命令已经独占两个串口，
不要同时启动阶段123/1234或另一个串口采集 launch。

Kalman TARE以进入PreGrasp后的第一帧有效六维力初始化偏置中心，因此传感器处于
竖直、水平或其他固定姿态都不依赖预设绝对零值。随后仍执行完整20 s偏置/漂移率
估计、异常门限和冻结。TARE期间必须保持当前姿态不动且不得接触目标；它补偿的是
该固定姿态下电子零偏与静态重力的合量。TARE结束后若大幅改变末端姿态，载荷重力
方向也随之变化，这属于动态工具重力模型问题，不能由一个冻结偏置等价替代。

该 launch 打开两个独立的 `1500000 8E1` 串口，自动发送连续输出启动命令，按
34-byte 帧头/帧尾和 CRC16-CCITT 解帧，每批只发布最新有效帧：

```text
/hps_ft060/left/wrench    geometry_msgs/WrenchStamped
/hps_ft060/right/wrench   geometry_msgs/WrenchStamped
```

要求：

- 每条消息包含 `Fx,Fy,Fz,Mx,My,Mz`；
- 力单位为 N，力矩单位为 N·m；
- 左右话题不能交换；
- 时间戳应单调，发布频率建议为 250 Hz；
- 厂商节点只发布原始数据，不再重复执行本工程的 20 s 软件 TARE 和 10 Hz 低通。

阶段123/1234默认自己启动这两个串口节点，因此不要同时运行上面的独立测试 launch，
否则同一串口会因被两个进程打开而冲突。使用外部厂家ROS采集节点时，执行阶段命令
增加 `start_hps_serial_drivers:=false`；外部节点仍必须满足上述消息合同。

### 3.3 硬件清零

安装末端工具后，让双臂和传感器完全静止、没有外部接触力，再通过厂商驱动执行
Hardware Zero。原 MATLAB V5 使用的清零帧为：

```text
F6 6F 03 00 00 0B F7 7D 6F F6
```

项目内置节点提供显式清零服务，绝不会在启动时自动清零。确认对应末端完全静止且
没有外部接触后，左右分别执行：

```bash
rosservice call /hps_ft060/left/hardware_zero
rosservice call /hps_ft060/right/hardware_zero
```

不要用 shell 直接向串口写入。硬件清零和软件 TARE 是两步：Hardware Zero 完成后，
ROS 在进入 PreGrasp 时仍会执行 20 s 同步 Kalman TARE。

### 3.4 原始话题检查

在启动机械臂运动前检查：

```bash
rostopic type /hps_ft060/left/wrench
rostopic type /hps_ft060/right/wrench
rostopic hz /hps_ft060/left/wrench
rostopic hz /hps_ft060/right/wrench
rostopic echo -n 1 /hps_ft060/left/wrench
rostopic echo -n 1 /hps_ft060/right/wrench
```

确认静止数据有限且没有 `NaN/Inf`。当前实机安装下，夹持压缩使两侧传感器坐标
`Fz<0`，配置使用 `force_sign_left/right=-1` 将控制标量 `Fg` 转换为正值。六维图中的
`Fz` 仍保留传感器坐标系的有符号值，`Fg` 才是供接触检测和导纳使用的正向力大小。
若以后改变传感器安装方向，只修改 `adaptive_compliance.yaml` 中对应符号，不要在多个
节点重复取反。

### 3.5 本工程的 HPS V5 处理链

实机 launch 自动启用以下链路：

```text
厂商原始 WrenchStamped
→ 固定工具重力项补偿
→ 至少 20 s 同步六轴 Kalman TARE
→ 偏置变化率连续稳定 2 s
→ 冻结偏置（漂移率只作诊断，不在 TARE 后外推）
→ 6×6 标定矩阵和标定偏置
→ 10 Hz 因果低通
→ 法向力 Fnorm
→ 抓取状态机/自适应导纳/运输控制
```

默认 Fz 标定系数为 `0.971441940531611`。所有数值均在
`src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml` 的
`force_sensor/hps_ft060e` 下。

处理状态：

| `ft_mode` | 含义 |
|---:|---|
| `-1` | 未到 PreGrasp，处理器复位并向上层输出安全零值 |
| `0` | PreGrasp 静止 TARE；机械臂必须保持不动 |
| `1` | 偏置冻结后的实时测量 |

检查命令：

```bash
rostopic echo /dual_elfin03_grasp/ft_mode
rostopic echo /dual_elfin03/ft/left/tare_ready
rostopic echo /dual_elfin03/ft/right/tare_ready
rostopic echo /dual_elfin03/ft/left/control_valid
rostopic echo /dual_elfin03/ft/right/control_valid
rostopic hz /dual_elfin03/ft/left/raw
rostopic hz /dual_elfin03/ft/right/raw
```

左右 `tare_ready` 都为 `true` 后先切换 mode 1；左右 `control_valid` 都为 `true`
后，抓取状态机才允许离开状态 0。任何一侧超过 50 ms 没有新数据都会使
`control_valid=false`；进入抓取后控制器会停止在线序列并输出 ROS error 日志。

不接实物的处理器合成数据自检：

```bash
roslaunch dual_elfin03_adaptive_compliance test_hps_ft060e_processing.launch
```

该测试为了缩短时间只在测试 launch 内把 TARE 覆盖为 1 s；实机仍使用 YAML 的
20 s。

### 3.6 传感器频率与 250 Hz 控制频率

HPS 原始频率可以高于或低于控制频率，入口采用“容量为 1、到达即覆盖”的最新值
邮箱，不使用累积 FIFO：

```text
HPS原始回调（queue_size=1）
→ 只覆盖保存最新六维力
→ 250 Hz定时器每周期取一次当时最新值
→ HPS处理输出（publisher queue_size=1）
→ 抓取控制订阅（subscriber queue_size=1）
→ 本周期控制计算
```

- 传感器快于 250 Hz：两个控制周期之间的中间帧主动丢弃，只处理最后一帧，不会
  排队堵塞或越来越旧；
- 传感器等于 250 Hz：正常一周期一帧；
- 传感器低于 250 Hz：控制周期暂时保持上一处理结果，但只有收到新帧才执行一次
  Kalman 测量更新；超过 `stale_timeout=0.05 s` 后 `control_valid=false`；
- 带非零 ROS 时间戳的倒序帧会被拒绝；厂家驱动时间戳为零时按本机到达顺序覆盖；
- `subscriber_buffer_bytes=4096` 只为容纳一条序列化 `WrenchStamped` 及传输开销，
  不是多帧应用层队列。

相关参数：

```yaml
force_sensor:
  hps_ft060e:
    update_rate: 250.0
    subscriber_buffer_bytes: 4096
    stale_timeout: 0.05
```

检查原始频率和规范化输出频率：

```bash
rostopic hz /hps_ft060/left/wrench
rostopic hz /hps_ft060/right/wrench
rostopic hz /dual_elfin03/ft/left/raw
rostopic hz /dual_elfin03/ft/right/raw
rostopic info /hps_ft060/left/wrench
rostopic info /dual_elfin03/ft/left/raw
```

规范化输出应接近 250 Hz。即使原始传感器更快，控制器也只消费每个 4 ms 周期所见
的最新帧。

实机是有意设计的多速率系统，不应把约 1300 Hz 的串口原始帧、250 Hz 力处理和
50 Hz `PushServoJ` 强行设成同一个频率：

```text
HPS串口约1300 Hz → 最新值邮箱(容量1) → 力处理/抓取控制250 Hz
                                        → streaming_reference队列1
双控制箱ReadActACS 50 Hz独立只读TCP线程 → joint_states队列1
双控制箱PushServoJ 50 Hz独立指令TCP线程
```

完整频率契约如下。规划轨迹的 100 Hz 是时间标记点，不按数组下标硬取样；抓取层和
TCP 驱动分别按当前墙钟时间进行插值/取最新值，因此 100→250 Hz 不要求整数倍。

| 边界 | 周期/频率 | 衔接方式 |
|---|---:|---|
| RRT 与 PreGrasp→Grasp 轨迹 | 0.010 s / 100 Hz | 按 `time_from_start` 插值 |
| MuJoCo 物理步进 | 0.001 s / 1000 Hz | 每 4 步发布一次反馈并保持一次力矩命令 |
| MuJoCo反馈、力处理、抓取、闭链控制 | 0.004 s / 250 Hz | 同周期 |
| HPS 串口原始帧 | 实测约 1300 Hz | 容量 1 最新值邮箱，主动丢弃中间旧帧 |
| 实机 ReadActACS / PushServoJ | 0.020 s / 50 Hz | 队列 1、零阶保持，每 5 个控制周期取最新参考 |
| 实时图 CSV 采样 | 0.020 s / 50 Hz | 仅记录，不参与控制 |

启动时会拒绝以下错误配置：HPS 处理周期不等于 4 ms、抓取与闭链控制周期不等、
MuJoCo 控制周期不是物理步进的整数倍、ServoJ/前瞻周期不符合 20 ms、消息过期门限
不足以覆盖规定周期。运行中还有两个连续超周期看门狗：

- 抓取/闭链控制：周期超过 12 ms（`3 × 4 ms`）连续 5 次，停止流式参考，底层进入
  stale-reference hold；
- 实机 TCP 指令：周期超过 40 ms（`2 × 20 ms`）连续 3 次，关闭左右 ServoJ 会话并
  将 `streaming_ready` 置为 false；单次网络尖峰只记录，不误触发停机。

阈值位于 `grasp.yaml/grasp_control/timing_watchdog` 与
`dual_hansrobot_tcp_driver.yaml/driver/timing_watchdog`。不要通过放宽阈值掩盖网络或
CPU 持续超时；出现停机后先检查控制箱独立网口、容器 CPU 占用及下面的实测频率。

反馈和指令使用每臂两条独立 TCP 连接，因此阻塞式 `ReadActACS` 不再占用
`PushServoJ` 的 20 ms 周期。实测频率分别用下面命令确认；绘图 CSV 为减负而降采样，
其约 7 Hz 行间隔不能代表控制频率：

```bash
rostopic hz /joint_states
rostopic hz /dual_elfin03_controller/streaming_reference
```

## 4. Docker：首次构建与日常进入

### 4.1 首次构建

宿主机终端：
The first command is for the machine version
```bash
cd ~/rrt_connect_machine_version/rrt_connect
export DISPLAY=${DISPLAY:-:0}
xhost +si:localuser:root

python3 docker/visual.py build --nvidia
python3 docker/visual.py vision-only --nvidia
```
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

构建成功必须看到：

```text
Workspace built for ROS_DISTRO=melodic
Melodic preflight passed
```

### 4.2 每次开机后的启动

NVIDIA Toolkit 配置不需要每次重做：

```bash
cd ~/rrt_connect
xhost +local:docker
export DISPLAY=${DISPLAY:-:0}
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml up -d melodic
```

### 4.3 打开“终端 1/终端 2”

后文每个“终端”都表示新开一个宿主机终端，然后执行：

```bash
cd ~/rrt_connect
docker compose -f docker/docker-compose.yml \
  -f docker/docker-compose.nvidia.yml exec melodic bash
source /opt/ros/melodic/setup.bash
source /ws/devel/setup.bash
```

修改源码后，在任意容器终端重新同步构建：

```bash
/docker/scripts/sync_project.sh
/docker/scripts/build_ws.sh
source /ws/devel/setup.bash
```

## 5. 阶段一：初始姿态 → PreGrasp

规划开始姿态来自请求时最新的 `/joint_states`，不是强制全零。只有 MuJoCo 默认
模型的 `initial_q` 默认是 12 个零。

### 5.1 MuJoCo：一个命令自动规划并运动

终端 1：

```bash
roslaunch dual_elfin03_bringup mujoco_planning_control.launch \
  show_viewer:=true \
  speed_scale:=0.30 \
  left_target_xyz:="[-0.125, 0.0, 0.065]" \
  left_target_rpy_degrees:="[0.0, 90.0, 0.0]" \
  right_target_xyz:="[0.125, 0.0, 0.065]" \
  right_target_rpy_degrees:="[0.0, -90.0, 0.0]"
```

`speed_scale=0.30` 表示速度上限乘 `0.30`、加速度上限乘 `0.30²`。仿真默认可用
`1.0`；首次实机建议从 `0.10` 或更低开始。它必须大于 0。

| 参数 | 含义 | 默认值 |
|---|---|---:|
| `show_viewer` | 是否显示 MuJoCo 窗口 | `true` |
| `realtime_factor` | 仿真墙钟倍率，不是轨迹速度 | `1.0` |
| `initial_q` | MuJoCo 12 轴初始角，rad | 全零 |
| `speed_scale` | 规划速度比例 | `1.0` |
| `allowed_computation_time` | 规划预算；0 使用 YAML | `0.0` |
| `desired_trajectory_time` | 期望轨迹时间；0 使用 YAML | `0.0` |
| `maximum_execution_time` | 最大轨迹时间；0 使用 YAML | `0.0` |
| `random_seed` | RRT 随机种子 | `1` |

### 5.2 MuJoCo：终端 1 启动，终端 2 发送目标

终端 1：

```bash
roslaunch dual_elfin03_bringup mujoco_planning_control.launch \
  run_single_target_test:=false show_viewer:=true
```

终端 2：

```bash
rosrun dual_elfin03_mujoco run_single_world_target_test.py \
  _speed_scale:=0.30 \
  _left_target_xyz:="[-0.125, 0.0, 0.065]" \
  _left_target_rpy_degrees:="[0.0, 90.0, 0.0]" \
  _right_target_xyz:="[0.125, 0.0, 0.065]" \
  _right_target_rpy_degrees:="[0.0, -90.0, 0.0]" \
  _random_seed:=1
```

### 5.3 实机：当前安全测试

终端 1先启动双TCP节点、规划器和真实 `/joint_states`，但禁止发送运动：

```bash
roslaunch dual_elfin03_bringup real_tcp_planning_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=false
```

终端 2验证12轴反馈和固定顺序：

```bash
rostopic hz /joint_states
rostopic echo -n 1 /joint_states
```

终端 2只测试从真实反馈开始规划，不执行运动：

```bash
rosrun dual_elfin03_mujoco run_single_world_target_test.py \
  _wait_for_torque_ready:=false \
  _speed_scale:=0.10 \
  _left_target_xyz:="[-0.125, 0.0, 0.065]" \
  _left_target_rpy_degrees:="[0.0, 90.0, 0.0]" \
  _right_target_xyz:="[0.125, 0.0, 0.065]" \
  _right_target_rpy_degrees:="[0.0, -90.0, 0.0]"
```

此时会生成轨迹，但TCP节点不会调用 `StartServo/PushServoJ`。检查结果正确后停止
终端 1，并以运动模式重新启动：

```bash
roslaunch dual_elfin03_bringup real_tcp_planning_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=true
```

终端 2再次运行上一条目标客户端。`auto_startup:=false` 表示两台机械臂应已由操作员
上电、连接控制器并使能；首次台架测试不要设为 `true`。

## 6. 阶段二：PreGrasp → Grasp 位置

### 6.1 MuJoCo：顺序测试阶段一和阶段二

终端 1：

```bash
roslaunch dual_elfin03_bringup mujoco_pregrasp_grasp_control.launch \
  show_viewer:=true
```

终端 2先执行阶段一：

```bash
rosrun dual_elfin03_mujoco run_single_world_target_test.py \
  _speed_scale:=0.30
```

确认已经停止在 PreGrasp 后，终端 2发送阶段二 Action。空 `pregrasp_state` 表示
读取当前实测 `/joint_states`：

```bash
rostopic pub -1 /plan_pregrasp_to_grasp/goal \
  dual_elfin03_msgs/PlanPregraspToGraspActionGoal \
  "{goal: {pregrasp_state: {name: [], position: []}, publish_trajectory: true}}"
```

### 6.2 只测试阶段二

MuJoCo 必须从真实 PreGrasp 关节角开始。把下面 12 个值替换为阶段一结果末行：

```bash
roslaunch dual_elfin03_bringup mujoco_pregrasp_grasp_control.launch \
  initial_q:="[q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12]"
```

然后在终端 2发送上一节 Action。

阶段二速度保持原 MATLAB 参数化方法，修改
`src/pregrasp_grasp/config/pregrasp_grasp.yaml`：

- `planning.approachDuration`：TCP 直线接近时间，增大表示更慢；
- `planning.minimumAlignmentDuration`：J6 调平最短时间；
- `planning.alignmentDurationSafetyFactor`：调平时间安全系数；
- `planning.maximumPathIntegrationStep`：路径积分最大步长。

### 6.3 实机

终端 1：

```bash
roslaunch dual_elfin03_bringup real_tcp_pregrasp_grasp_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=false
```

终端 2发送同一个 `/plan_pregrasp_to_grasp/goal` 做无运动规划验证。验证后停止终端 1，
把 `command_output_enabled` 改为 `true` 再启动，并在终端 2重新发送 Action。
阶段二的运动速度仍由 `approachDuration` 等 MATLAB 对应参数决定；`velocity_scale`
是驱动边界的额外硬限速，不改变路径几何。

## 7. 阶段三：Grasp 位置 → 目标抓取力

### 7.1 MuJoCo：手动开始完整抓取控制

终端 1：

```bash
roslaunch dual_elfin03_bringup mujoco_adaptive_grasp_control.launch \
  show_viewer:=true auto_start:=false
```

终端 2：

```bash
rosservice call /dual_elfin03_grasp/start
rostopic echo /dual_elfin03_grasp/state
```

停止在线参考并让底层保持当前位置：

```bash
rosservice call /dual_elfin03_grasp/stop
```

状态编号：`0` 去皮、`1` 双侧搜索、`2/3` 单侧接触、`4` 双侧稳定、`5` 力渐增、
`6` 自适应导纳稳定确认、`7` 完成、`99` 故障。

主要参数位于 `src/dual_elfin03_grasp/config/grasp.yaml`：

- `hold_force`：左右法向抓取力平均值的目标，当前 `25 N`；平衡项同时抑制左右力差；
- `force_ramp_duration`：达到目标力的五次渐增时间；
- `hard_force_limit`：硬安全阈值，必须大于 `hold_force`；
- `search_duration`、`extra_search_distance`：接触搜索；
- MATLAB/MuJoCo 基础配置按原状态机以规划时间结束搜索，并在 state 5 接触丢失时
  立即 fault。仅实机覆盖增加 `search_completion_position_tolerance=0.001 m`，要求未接触
  机械臂的实测 TCP 到达搜索终点；同时增加 `force_contact_recovery_time=0.50 s`，容许
  物理弹性接触的短时回弹。硬力上限始终立即生效；
- MATLAB/MuJoCo 闭链抓取采用最终调试值：`force_rate_gain=1.5`、
  `delta_velocity_max=0.00045 m/s`、`update_decimation=5`（50 Hz）、
  `natural_frequency=10 rad/s`；
- 上述值保留在基础 `grasp.yaml`，供 MATLAB/MuJoCo 回归使用。实机位置
  `ServoJ` 使用 `0.02 s` 周期与 `0.02 s` lookahead，`real_*.launch` 会在基础 YAML 后自动加载
  `grasp_real_hardware_override.yaml`：力渐增 6 s、`force_rate_gain=0.5`、力变化率
  截止频率 1 Hz、最大导纳闭合速度 0.45 mm/s、自适应更新 10 Hz、
  `damping_ratio=2`。`natural_frequency=10 rad/s` 不再重复覆盖，直接继承 MATLAB
  基础值。state 6/7 还启用连续的实机
  近目标速度包络：`settling_force_band=0.5 N`、
  `settling_velocity_gain=1.5e-4 m/(s*N)`、`settling_hold_duration=0.0 s`。
  2026-09-27 实测证明旧的 1 s 冻结产生了严格对应的 1.001 Hz 继电极限环，且该
  冻结不存在于 MATLAB 控制器，因此已禁用；现在只连续缩小近目标修正速度。
  2026-10-09 08:13 状态7在线辨识试验将运输力误差RMSE从2.19 N降至1.52 N；
  剩余误差方差的87.9%来自1秒以上低频趋势，且95.6%的有效修正样本受上述连续速度
  包络限制，因此仅将包络斜率提高50%，没有提高辨识更新率或放宽速度硬上限；
  目标仍为 25 N，最终实验的统一 `F_tol` 为 0.5 N。2026-10-09 数据还表明
  接触松弛会在原 4.95 mm 故障边界前阻止2 s稳定确认，因此实机覆盖仅将
  `delta_max` 从 MATLAB/MuJoCo 的 5.0 mm 增至 12.0 mm；该实机值依据
  2026-10-09 06:10 测得约 2574 N/m 的等效接触刚度确定（达到 25 N
  约需 9.4 mm，总量保留至 12 mm）；状态机、确认时间和
  硬力上限均未改变；
- 实机的 `velocity_scale` 仍控制阶段1自由空间运动，但接触段阶段2另由
  `execution_timing.contact_approach_velocity_scale_max=0.10` 限速。因此即使启动命令
  设为 `velocity_scale:=0.50`，PreGrasp→Grasp也只按0.10执行。接触确认时间在实机
  覆盖中为 `0.012 s`（3个250 Hz有效样本），避免原50 ms确认期间位置伺服继续压入；
- 双控制箱的状态读取和 ServoJ 下发不仅左右并行，而且反馈/指令采用独立TCP线程；
  当前使用 `StartServo(0.02,0.02)`；若仍持续出现明显
  `dual TCP cycle overrun`，应先排查控制箱网络延迟，不能放宽 `F_tol` 掩盖；
- `admittance.mass_initial`、`damping_initial`：初始导纳；
- `admittance.delta_velocity_max`：最大额外闭合速度；
- 自适应辨识严格采用 MATLAB 的完整二阶环境模型
  `F-F0 = Me*deltaDDot + Be*deltaDot + Ke*delta`，加速度辨识低通为 3 Hz；当加速度
  回归量不可独立观测时冻结 `Me`，只更新 `Be/Ke`。辨识得到的新 `Md/Bd` 经一拍延迟
  在下一 250 Hz 周期生效，与 Simulink 的 Unit Delay8/9 一致；
- `admittance.settling_force_band`、`settling_velocity_gain`、
  `settling_hold_duration`：只由实机覆盖文件启用的 state 6/7 近目标速度包络；
  `settling_hold_duration` 必须保持 0，不能重新引入周期性冻结。它们不是新的完成
  判据，完成仍要求原 `F_tol` 连续满足；
- `adaptive.enabled`：是否启用原自适应辨识。MATLAB 生成模型中的
  `TransportIdentificationNot` 会在状态7冻结最终辨识参数，因此
  `adaptive.update_during_transport` 默认 `false`。仅实机研究长时间运输时，可在启动
  命令中显式加入 `adaptive_update_during_transport:=true`；它仍采用实机覆盖的10 Hz
  更新、1%参数滤波与原参数边界，不增加运输稳定判定，也不会令状态7回跳。

修改 YAML 后必须重新同步并重启节点，不能在运动中随意改变这些值。

全过程共同的 `F_tol` 只修改基础 `grasp.yaml`；实机专用延迟、速度和行程余量只修改
`src/dual_elfin03_grasp/config/grasp_real_hardware_override.yaml`。不要把实机覆盖项写回
MATLAB/MuJoCo 基础参数。实时记录现已额外保存 `delta`、`delta_dot`、自适应
质量/阻尼、辨识环境阻尼/刚度、绝对/相对位姿误差、实际加载的 `F_tol`、连续
稳定时间以及力/力差/速度/位姿四个门控状态。CSV 采样使用独立 50 Hz ROS
定时器，Docker/X11 图形刷新变慢不会再把记录频率拖到约 7 Hz。

### 7.2 实机接口命令

双臂TCP驱动和项目内置的左右 HPS-FT060E 串口采集节点已经集成。容器必须按第3.2节
映射 `/dev/hps_ft_left`、`/dev/hps_ft_right`，采集节点随后发布：

```text
/hps_ft060/left/wrench
/hps_ft060/right/wrench
```

终端 2的软件栈入口：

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

该入口不会自动运动。确认关节、力单位、传感器坐标轴、力正方向和去皮结果后，终端 3
才执行：

```bash
rosservice call /dual_elfin03_grasp/start
```

该实机入口自动启用 HPS-FT060E V5 处理：进入 PreGrasp 后保持静止 TARE 20 s，
完成六轴偏置/漂移率卡尔曼估计后冻结偏置，再执行 Fz 标定、10 Hz 低通和 50 ms
数据有效性检查。左右两侧必须同时 `tare_ready=true` 且 `control_valid=true`，状态机
才从 mode 0 进入接触搜索。硬件清零仍由厂商驱动负责。

### 7.3 六维力、mode 和 Fg 实时图及数据保存

阶段三、四的 MuJoCo 和实机 launch 默认都带 `show_runtime_plot:=true`。从进入
PreGrasp 开始，窗口持续显示左右各六维力/力矩、抓取 mode、运输 mode、实时平均
抓取力 `Fg` 和目标力 `Fd`。关闭进程时自动保存 CSV、MAT、PNG 到
`/root/dual_elfin03_outputs`。可这样改目录或关闭窗口（数据仍保存）：

```bash
roslaunch dual_elfin03_bringup real_adaptive_grasp_control.launch \
  show_runtime_plot:=false plot_output_directory:=/ws/outputs
```

不接实机、只检查转换后的处理链：

```bash
roslaunch dual_elfin03_adaptive_compliance test_hps_ft060e_processing.launch
```

## 8. 像 Simulink 一样连续执行全过程

全过程文件已经存在；推荐直接使用第 1.1 节统一命名的一键入口：

| 环境 | 一条连续执行入口 | 自动覆盖的阶段 |
|---|---|---|
| MuJoCo | `dual_elfin03_bringup/mujoco_stage1234.launch` | 当前反馈→在线规划 PreGrasp/Grasp→抓取力稳定→闭链运输 |
| 实机 | `dual_elfin03_bringup/real_stage1234.launch` | 实测起点→在线规划 PreGrasp/Grasp→20 s HPS TARE→抓取力稳定→闭链运输 |

这两个主入口使用第 1.1 节给出的世界目标参数，运行时在线产生两段控制参考，完全
不读取 MAT。完整命令和安全参数以第 1.1 节为准。

下面第 8.1、8.2 节保留的是 MAT 回放/回归方法。它们与 Simulink 一样加载已经
准备好的两段控制参考：

```text
/root/dual_elfin03_outputs/elfin3_dual_rrt_control_reference.mat
/root/dual_elfin03_outputs/elfin3_dual_pregrasp_grasp_control_reference.mat
```

它们不会在每次启动时重新调用 RRT。第一份 MAT 的首行必须对应本次初始姿态；实机
启动服务会用 `initial_position_tolerance` 检查，不匹配就拒绝启动。若要从新的任意
实机姿态开始，必须先由阶段一规划器根据最新 `/joint_states` 重新规划并生成/确认
对应参考，再执行连续入口。

### 8.1 MuJoCo：MAT 回放/回归备选

此入口顺序执行：

```text
Home/初始参考 → PreGrasp → 0.30 s FT 去皮 → Grasp 名义轨迹
→ 在线接触搜索 → 力渐增 → 自适应导纳 → 抓取稳定
```

必须先存在：

```text
/root/dual_elfin03_outputs/elfin3_dual_rrt_control_reference.mat
/root/dual_elfin03_outputs/elfin3_dual_pregrasp_grasp_control_reference.mat
```

宿主机对应 `rrt_connect/outputs`。两个 MAT 都必须包含 `time/q/dq/ddq`，且拼接处
连续。如果文件尚不存在，可先用下面的严格分阶段流程生成。

终端 1：

```bash
roslaunch dual_elfin03_bringup mujoco_pregrasp_grasp_control.launch \
  show_viewer:=true
```

终端 2先生成并执行“初始→PreGrasp”参考：

```bash
roslaunch dual_elfin03_planner test_single_world_target_trajectory.launch \
  create_gif:=false
```

机械臂停稳在 PreGrasp 后，终端 2再生成并执行“PreGrasp→Grasp”参考：

```bash
roslaunch pregrasp_grasp test_pregrasp_to_grasp.launch
```

两个命令分别写入上述两个 MAT。第一条是 MATLAB 测试文件的回归入口，阶段一起点
使用规划 YAML 的 `qPlanningStart`；第二条从当时的 `/joint_states` 读取真实
PreGrasp 末态，因此无需手抄 12 个关节角。若实机当前起点不是该
`qPlanningStart`，应先使用阶段一 Action 从实测 `/joint_states` 规划并验证，不能把
不匹配的旧 MAT 强行用于连续执行。

准备好后，停止上述 launch，在新的终端 1执行（只到抓取力稳定，不运输）：

```bash
roslaunch dual_elfin03_bringup mujoco_adaptive_grasp_control.launch \
  show_viewer:=true auto_start:=true
```

终端 2监视：

```bash
rostopic echo /dual_elfin03_grasp/state
rostopic echo /dual_elfin03_grasp/diagnostics
rostopic echo /dual_elfin03_grasp/complete
```

这个入口播放已经生成的整段参考，因此阶段一、二的速度由 MAT 时间列决定；不能再
用 `speed_scale` 改写。要改变速度，应重新规划并生成两份 MAT。

### 8.2 实机：MAT 回放/回归备选

双臂TCP执行入口已经接通。按第3.2节映射两个串口、两份 MAT 已验证且实机当前
姿态与第一份 MAT 起点一致后执行：

```bash
roslaunch dual_elfin03_bringup real_adaptive_grasp_control.launch \
  left_robot_ip:=192.168.1.11 \
  right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 \
  auto_startup:=false \
  command_output_enabled:=true \
  start_hps_serial_drivers:=true \
  left_hps_port:=/dev/hps_ft_left right_hps_port:=/dev/hps_ft_right \
  auto_start_grasp:=false
```

终端 3检查 `/joint_states` 和两个 wrench 话题后启动全过程：

```bash
rosservice call /dual_elfin03_grasp/start
```

台架验证完成后，才可把 `auto_start_grasp:=true` 作为真正的一条连续执行命令。
这里的 `PushServoJ` 是已确认的实机位置/速度硬件边界；MuJoCo launch 没有改动，
仍使用计算力矩控制。

完整实机 launch 参数：

| 参数 | 含义 | 首次测试建议 |
|---|---|---|
| `left_robot_ip` | 左控制箱 | `192.168.1.11` |
| `right_robot_ip` | 右控制箱 | `192.168.0.10` |
| `velocity_scale` | 实机执行边界速度比例 | `0.10` 或更低 |
| `command_output_enabled` | 是否真正调用双臂在线伺服 | 先 `false`，确认后 `true` |
| `auto_startup` | 是否由驱动执行上电/使能 | `false` |
| `auto_start_grasp` | 反馈就绪后是否自动执行整段 | `false` |
| `left_hps_wrench_topic` | 左传感器厂商原始话题 | `/hps_ft060/left/wrench` |
| `right_hps_wrench_topic` | 右传感器厂商原始话题 | `/hps_ft060/right/wrench` |
| `start_hps_serial_drivers` | 是否由本项目直接打开两个串口 | 内置采集时 `true` |
| `left_hps_port` | 左传感器容器设备 | `/dev/hps_ft_left` |
| `right_hps_port` | 右传感器容器设备 | `/dev/hps_ft_right` |
| `show_runtime_plot` | 显示六维力、mode、Fg/Fd | `true` |
| `plot_output_directory` | CSV/MAT/PNG 保存目录 | `/root/dual_elfin03_outputs` |

启动服务会检查实测初始姿态和第一份 MAT 的首行，默认最大差值为 `0.5°`。不匹配时
服务会拒绝启动，而不是把机械臂拉向旧起点。

## 9. 阶段四：闭链运输与力/位混合控制

这一阶段已按 `Copy_of_rm75_joint_control.slx` 的实际信号链接到抓取状态 `7`：

```text
物体多段五次轨迹
→ TransportGraspTarget（物体位置 + 抓取导纳 delta/deltaDot/deltaDDot）
→ 相对闭链加速度约束（优先级 1）
→ 左主臂绝对/物体运输任务（优先级 2）
→ 关节限位联合零空间（优先级 3）
→ 加速度/速度/位置限幅积分
```

这里没有增加 MoveIt，也没有添加 MATLAB 中不存在的力/位选择矩阵。力通道继续使用
抓取阶段的自适应导纳；位置通道使用物体运输参考，两者沿左右 TCP 局部 Z 轴在
`TransportGraspTarget` 中组合。state 7 的第一个周期捕获物体—TCP、左右 TCP 相对
关系和导纳位移基线，并从当前 `q/dq/ddq` 无扰接管。

### 9.1 MuJoCo 连续测试

终端 1：

```bash
roslaunch dual_elfin03_bringup mujoco_grasp_transport_control.launch \
  show_viewer:=true auto_start:=true realtime_factor:=1.0 transport_loop:=false
```

终端 2：

```bash
rostopic echo /dual_elfin03_grasp/state
rostopic echo /dual_elfin03_transport/state
rostopic echo /dual_elfin03_transport/diagnostics
rostopic echo /dual_elfin03_transport/complete
```

运输状态：`0` 等待抓取完成，`1` 闭链运输中，`2` 非循环轨迹时间结束。轨迹结束后
控制器继续保持最终物体位姿和抓取力，不会自动松爪。`transport_loop:=true` 时状态
保持为 `1`，轨迹连续循环，直到手动停止或安全监控触发故障。

### 9.2 实机连续测试

容器映射两只 HPS-FT060E 后，先以禁止机械臂输出方式启动；该命令同时启动左右
串口采集节点，并发布 `/hps_ft060/left/wrench`、`/hps_ft060/right/wrench`：

```bash
roslaunch dual_elfin03_bringup real_grasp_transport_control.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false \
  command_output_enabled:=false auto_start_grasp:=false \
  start_hps_serial_drivers:=true \
  left_hps_port:=/dev/hps_ft_left right_hps_port:=/dev/hps_ft_right
```

确认关节顺序、初态、力单位/方向、去皮和四段闭合路径安全后，停止终端 2并将
`command_output_enabled:=true` 重新启动。终端 3执行：

```bash
rosservice call /dual_elfin03_grasp/start
```

实机仍只在 TCP 驱动边界执行位置/速度参考；MuJoCo 仍执行计算力矩。若仅测试到
抓取力而不运输，继续使用 `real_adaptive_grasp_control.launch`。

推荐按以下终端分工执行完整“当前姿态→PreGrasp→Grasp→目标抓取力→闭链运输”：

传感器串口已经由同一个实机 launch 管理，不要再额外启动第二份采集节点。需要使用
外部厂家节点时才设置 `start_hps_serial_drivers:=false`。

终端 2：第一次先禁止运动启动全栈：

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

终端 3：同时检查机器人和传感器：

```bash
rostopic hz /joint_states
rostopic echo -n 1 /joint_states
rostopic hz /hps_ft060/left/wrench
rostopic hz /hps_ft060/right/wrench
rosparam get /force_sensor/hps_ft060e
rosparam get /grasp_control
rosparam get /closed_chain_transport
```

确认关节顺序、初始参考、场景、碰撞、工具安装、Fz 方向和单位都正确后，停止终端 2，
把 `command_output_enabled` 改为 `true` 重新启动同一命令。终端 4手动开始：

```bash
rosservice call /dual_elfin03_grasp/start
```

此后不需要再发送阶段切换命令。控制器按参考时间进入 PreGrasp；到达后
`ft_mode=0` 并保持 20 s，左右 TARE/有效性联锁通过后自动进入接触搜索，抓取状态
达到 `7` 说明最终实验 `F_tol=0.5 N` 等全部完成条件已经连续满足，并按 MATLAB/Simulink
条件 `state == 7 && !fault` 直接保持闭链力/位混合控制。不存在按平均力误差、左右
力差或相对位姿误差退出运输并回到阶段3的第二道锁存门。全过程监视：

```bash
rostopic echo /dual_elfin03_grasp/state
rostopic echo /dual_elfin03_grasp/complete
rostopic echo /dual_elfin03_transport/state
rostopic echo /dual_elfin03_transport/complete
rostopic echo /dual_elfin03/ft/left/control_valid
rostopic echo /dual_elfin03/ft/right/control_valid
```

不要在第一次实机测试中使用 `auto_start_grasp:=true`。只有在手动启动全过程已经重复
验证后，才可将它设为 `true`；这只省略最后的 service 调用，不会省略安全检查。

### 9.3 运输参数

运输路径、请求时间、笛卡尔速度/加速度包络、闭链/绝对任务增益、DLS 阻尼、滤波和
零空间参数均在
`src/dual_elfin03_closed_chain_transport/config/closed_chain_transport.yaml`。默认四段闭合路径为：

```text
[0, 0, +0.30] m → [0, -0.20, 0] m → [0, 0, -0.30] m → [0, +0.20, 0] m
```

根据五次轨迹峰值约束，默认请求时间 `[8, 4, 8, 4] s` 会自动扩展为
`[24, 16, 24, 16] s`。`loop: false` 单次执行并保持终点；`loop: true` 或启动参数
`transport_loop:=true` 会无限循环。循环模式要求所有增量列之和为零，否则节点拒绝启动，
避免周期边界发生位置跳变。修改 YAML 后重启节点即可生效。实机六维力传感器接口及话题位于
`src/dual_elfin03_hybrid_force_position/config/hybrid_force_position.yaml` 和
`src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml`；厂家标定、坐标变换、
HPS-FT060E 的卡尔曼、冻结偏置、标定、低通和数据过期判断参数均位于后一文件；
真实安装后的重力项、坐标方向和厂家标定矩阵仍应使用现场标定结果更新 YAML。

MuJoCo直接使用基础YAML中的1 ms内部参考/积分子步、原闭链增益与15 Hz导数滤波。
实机保持相同的闭链优先级、力/位混合公式、轨迹和直接状态7接管，但通过
`grasp_real_hardware_override.yaml` 使用4 ms积分、较低任务带宽和2 Hz导数滤波，以匹配
50 Hz位置ServoJ边界。`Jdot*qdot`属于实测反馈项：只在收到新的
`joint_states`样本时更新，并采用相邻样本的真实时间差；不能把实机50 Hz零阶保持
反馈伪装成1 ms MuJoCo状态重复求导。这个采样适配不改变闭链公式、增益、优先级或
运输切换条件。实机覆盖只改变硬件接口所需的周期和带宽，不增加稳定性门、回跳、
渐入或新的选择矩阵；状态7期间两种执行环境仍使用同一套闭链相对任务、物体绝对
位置任务与抓取力导纳。
MATLAB/MuJoCo 默认在进入状态7后冻结环境辨识；实机也保持这一默认行为。若需要研究
运动过程中接触参数的缓慢变化，可在 `real_stage1234.launch` 增加
`adaptive_update_during_transport:=true`。这是显式实验选项，不应与
`transport_loop:=true` 混淆：前者控制状态7辨识，后者只控制四段轨迹是否循环。
物体运输基准位姿采用当前
`grasp_transport_plan_control/initial_grasp_control.m` 的 `[0, 0, 0.065] m`；旧 ERT
快照中的 `[0.45, 0, 0.85] m` 已不再作为参数权威。

## 10. 分开测试与诊断

预检：

```bash
/docker/scripts/preflight_melodic.sh
```

阶段一规划文件、图片和 GIF：

```bash
roslaunch dual_elfin03_planner test_single_world_target_trajectory.launch \
  create_gif:=true
```

阶段二规划文件、图片和 GIF：

```bash
roslaunch pregrasp_grasp test_pregrasp_to_grasp.launch
```

无 MuJoCo、无实机，仅启动软件并禁止输出：

```bash
roslaunch dual_elfin03_bringup planning_control.launch \
  command_output_enabled:=false
```

常用检查：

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

### 10.1 HPS 诊断数组

`/dual_elfin03/ft/left/diagnostics` 和右侧同名结构是
`std_msgs/Float64MultiArray`：

| 索引 | 内容 |
|---|---|
| `0..5` | 六轴偏置估计/冻结偏置 |
| `6..11` | 六轴漂移率诊断 |
| `12..17` | 六轴测量噪声标准差 |
| `18` | `Fnorm` |
| `19` | TARE 进度 `0..1` |
| `20` | `tare_ready` |
| `21` | `control_valid` |
| `22` | TARE 实际经过时间，秒 |

### 10.2 常见故障

| 现象 | 检查 |
|---|---|
| 一直停在抓取 state 0 | 原始话题频率、`tare_ready`、时间戳单调性、有效样本数，以及偏置变化率是否满足稳定阈值 |
| TARE 已完成但不搜索 | 左右 `control_valid` 是否同时为 true |
| Fz 为负但 Fg 应为正 | 保留六维 Fz 符号；只用 YAML 的左右 `force_sign` 规范化控制标量 Fg |
| 静止仍有明显恒定力 | 重新 Hardware Zero；检查工具重力项和安装姿态 |
| 抓取中突然停止 | 原始数据是否超过 50 ms 中断、是否超过硬力上限、关节反馈是否超时；TCP 日志中的 `fsm/robot_state/axis_errors` 可区分控制箱安全停止 |
| `/start` 返回起点不匹配 | 当前 `/joint_states` 与第一份 MAT 首行不是同一姿态 |
| 没有实时窗口 | 宿主机重新执行 `xhost +local:docker`，检查 `$DISPLAY` 和 `glxinfo -B` |
| 只想保存不显示 | `show_runtime_plot:=false`；退出时仍保存 CSV/MAT |

### 10.3 Elfin 控制箱安全碰撞

不要把 Pinocchio 规划碰撞检查与控制箱安全碰撞混为一项：前者在生成路径时执行，后者
由两台 Elfin 控制箱依据关节力矩和安全参数独立执行。厂商 V5 TCP 协议没有提供关闭
安全碰撞的接口，本项目不会伪造命令或在启动时自动关闭它。

厂商《Elfin 软件操作说明书》要求在示教器“配置 → 安全限制”中验证密码后配置正常/
缩减模式，并明确要求先做风险评估；等级越低越不敏感，但安全风险越高。发生误触发时
按以下顺序处理：

1. 在两台控制箱中分别设置与实际一致的末端总负载、质心和安装角度；负载必须包含
   法兰转接件、HPS-FT060E、夹具及抓取物。
2. 确认本体辨识文件与 Elfin03 型号一致。
3. 在有围栏、急停可达并完成风险评估后，才由授权人员调整安全等级；不要以关闭安全
   功能代替正确负载配置。
4. 重新运行时查看 TCP 错误后的 `controller={fsm, robot_state, axis_errors}`。FSM `21`
   表示安全碰撞停止；返回 `20018` 本身只表示当前状态机拒绝命令；`20021` 才是目标
   点自碰撞。

### 10.4 输出文件

Compose 把宿主机 `rrt_connect/outputs` 映射为容器
`/root/dual_elfin03_outputs`。主要文件包括：

```text
elfin3_dual_rrt_control_reference.mat
elfin3_dual_pregrasp_grasp_control_reference.mat
dual_ft_mode_fg_YYYYMMDD_HHMMSS.csv
dual_ft_mode_fg_YYYYMMDD_HHMMSS.mat
dual_ft_mode_fg_YYYYMMDD_HHMMSS.png
```

## 11. 参数文件索引

### 11.1 `T_grasp_tare` 与 `F_tol` 的唯一 ROS 修改入口

不要修改 Python 默认值、launch 或生成的 C++。当前 ROS 运行时只修改以下 YAML，
然后重新同步并重启节点：

| MATLAB 名称 | 环境/用途 | ROS YAML 键 | 当前值 | 实际使用位置 |
|---|---|---|---:|---|
| `T_grasp_tare` | MuJoCo/XML 虚拟力传感器 | `grasp_control/tare_duration` | `0.30 s` | 抓取状态机 state 0 的定时 TARE |
| `T_grasp_tare` | 实机 HPS-FT060E | `force_sensor/hps_ft060e/tare_duration` | `20.0 s`（最短） | 达到时间且偏置率连续稳定后，左右 ready/valid 联锁 |
| `F_tol` | MuJoCo和实机、抓取及运输保持 | `grasp_control/force_tolerance` | `0.5 N` | state 5/6/7 的 `abs(Fg-F_hold)` 判断 |

文件位置：

```text
src/dual_elfin03_grasp/config/grasp.yaml
src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml
```

修改示例：

```yaml
# grasp.yaml
grasp_control:
  tare_duration: 0.30       # 仅 MuJoCo/simple FT
  force_tolerance: 0.5      # F_tol，抓取和运输共同使用

# adaptive_compliance.yaml
force_sensor:
  hps_ft060e:
    tare_duration: 20.0     # 实机 HPS T_grasp_tare 最短时间
    tare_stability_rate_limits: [0.02, 0.02, 0.02, 0.002, 0.002, 0.002]
    tare_stability_hold_time: 2.0
```

修改后执行：

```bash
/docker/scripts/sync_project.sh
/docker/scripts/build_ws.sh
source /ws/devel/setup.bash
```

必须重启对应 launch；控制器启动时一次性读取参数，不支持运动中热修改。重启后确认：

```bash
rosparam get /grasp_control/tare_duration
rosparam get /force_sensor/hps_ft060e/tare_duration
rosparam get /grasp_control/force_tolerance
rosparam get /grasp_control/control_period
rosparam get /grasp_control/admittance/settling_hold_duration
```

启动日志还会打印 `grasp stability gate loaded`，其中给出该进程真正读取到的
`F_tol`、连续确认时间、速度阈值和实机近目标参数；这比只查看磁盘 YAML 更可靠。

MATLAB 原文件目前并不完全一致，ROS 不会同时读取这些源文件：

| MATLAB/生成文件 | `T_grasp_tare` | `F_tol` |
|---|---:|---:|
| `dual_arm_dynamique_pregrasp_grasp_control/initial_grasp_control.m` | `0.30 s` | `0.001 N` |
| 对应生成 `Copy_of_rm75_joint_control_data.cpp` | `0.30 s` | `0.001 N` |
| `grasp_transport_plan_control/initial_grasp_control.m` | `0.30 s` | `0.1 N` |
| 对应运输生成 `Copy_of_rm75_joint_control_data.cpp` | `0.30 s` | `0.01 N` |
| `filter_sensor/.../HPS_FT060E_TimeSync_Calibrated_InitSection_V5.m` | `20.0 s` | 不定义 |

最终实验按用户指定明确采用 `force_tolerance: 0.5`。这相对运输初始化文件的
`F_tol=0.1 N` 是有意的实验容差调整，并非算法或状态机改写。运输生成代码中的
`0.01 N` 和早期预抓取—抓取文件中的 `0.001 N` 是历史上彼此不一致的值，当前 ROS
不读取它们。ROS 全过程只使用上述一个 YAML 值，保证进入运输前后不会突然换阈值；
实机 `settling_force_band` 必须与它相等，否则控制器启动即报配置错误并拒绝运动。

### 11.2 为什么不能把 250 Hz 直接改成 1000 Hz

规划控制参考的周期是 `0.01 s`（100 Hz）；MuJoCo 动力学积分周期是 `0.001 s`
（1000 Hz）；抓取外环是 `0.004 s`（250 Hz）；实机双控制箱的反馈和 ServoJ 边界
是 `0.02 s`（50 Hz）。这些是不同层的多速率周期，不应强行设成相同值。

把实机抓取外环改为 1000 Hz 只会在相邻两个 50 Hz 实机反馈之间重复使用同一状态
约 20 次，并增加 TCP/调度抖动；它不能增加机械臂或传感器的有效闭环带宽，也不会
消除约 1 Hz 的接触极限环。当前所有实时订阅均使用 `queue_size=1`，控制器总是读取
回调保存的最新样本；频率不同不会形成旧消息队列。判断运行频率是否异常应查看
启动时的频率契约检查、watchdog 和 `dual TCP cycle overrun`，而不是把所有周期改成
1000 Hz。

其余搜索结果均不是生产参数修改入口：

- `dual_elfin03_grasp/core.py` 只读取 `tare_duration/force_tolerance` 并执行状态转换；
- `hps_ft060e.py` 的构造默认值 `20.0` 是代码级后备值，ROS 节点实际传入 YAML；
- `test_hps_ft060e_processing.launch` 把 TARE 改为 `1.0 s`，仅用于合成数据自检；
- `test_hps_ft060e_processor.py` 和 `test_grasp_core.py` 中的短时间/容差只属于单元测试；
- MATLAB `Copy_of_...`、`slprj`、`ert_rtw` 和生成 C++ 是转换依据，不参与当前 ROS
  运行，修改它们不会改变 ROS 实机或 MuJoCo 参数。

| 内容 | 文件 |
|---|---|
| RRT、IK、碰撞、轨迹速度/加速度 | `src/dual_elfin03_planner/config/dual_arm_efin3_config.yaml` |
| PreGrasp→Grasp 调平和直线接近 | `src/pregrasp_grasp/config/pregrasp_grasp.yaml` |
| 计算力矩与关节限幅 | `src/dual_elfin03_trajectory_control/config/trajectory_control.yaml` |
| 实机双TCP地址、位置/速度限幅、超时 | `src/hansrobot_tcp_driver/config/dual_hansrobot_tcp_driver.yaml` |
| 抓取状态机、目标力、自适应导纳 | `src/dual_elfin03_grasp/config/grasp.yaml` |
| HPS 原始/规范话题、20 s TARE、Kalman、标定、法向、低通和有效性 | `src/dual_elfin03_adaptive_compliance/config/adaptive_compliance.yaml` |
| 多段物体轨迹、循环选项、闭链/绝对任务、DLS、滤波和限幅 | `src/dual_elfin03_closed_chain_transport/config/closed_chain_transport.yaml` |
| 运输期间抓取导纳—位置参考耦合及实机 FT 接口 | `src/dual_elfin03_hybrid_force_position/config/hybrid_force_position.yaml` |
| MuJoCo 模型和虚拟六维力传感器 | `src/dual_elfin03_description/mujoco/dual_arm_elfin3_torque_grasp.xml` |

转换对照：

- `docs/MATLAB_TO_ROS_TRACEABILITY.md`
- `docs/PREGRASP_GRASP_CONVERSION_TRACEABILITY.md`
- `docs/ADAPTIVE_GRASP_CONTROL_TRACEABILITY.md`
- `docs/GRASP_TRANSPORT_CONVERSION_TRACEABILITY.md`
- `docs/HPS_FT060E_PROCESSING_TRACEABILITY.md`
