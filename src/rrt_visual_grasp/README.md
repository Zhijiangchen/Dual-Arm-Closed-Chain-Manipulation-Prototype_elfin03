# 视觉 → 双臂抓取 → 运输 → 退离 → 回初始姿态

本包已并入 `rrt_connect/src`。D415、分割、ROS 和 FoundationPose 在同一台 Ubuntu 主机的 Docker 容器中运行。默认不再连接矩池云；旧流程可用 `python3 docker/visual.py run --cloud` 选择。
本文下方历史段落中涉及“云端”或“SSH”的操作说明，只适用于显式指定 `--cloud` 的兼容模式；默认模式均使用本地位姿服务。

**2026-11-08：已加入统一 Docker 部署。** 环境构建与预检统一见
[项目主 README](../../README.md)。视觉进程在 `vision` 容器运行，ROS 在原 `melodic` 容器运行，
同一套 Compose 与宿主机标准库启动器管理两者。宿主机不需要安装视觉依赖或创建虚拟环境。
2026-11-09 用户提供的 Ubuntu 日志已确认两个镜像构建、Melodic 预检、CPU 分割推理和
D415 对齐 RGB-D 采集通过；SSH 云端推理和机械臂整流程尚待验证。
旧版预检后若遇到 `session.lock` 权限错误，按主 README 的输出目录权限修复步骤处理，无需重建镜像。

## 数据与坐标约定

`pause_capture_after_sample: true`：每轮20秒采样后，通过共享目录的控制/确认文件暂停
相机、分割、推理和窗口；排空在途请求，确认暂停后返回目标。运动期间不运行视觉计算，
下一轮 `/visual_grasp/sample` 才恢复采集。确认带独立令牌，上一轮确认不会释放本轮规划。
不启用此参数时兼容独立 JSON 输入；当前 Docker 默认启用。

按用户要求已撤回视觉桌面高度覆盖，继续使用原项目 world Z=0 的模型桌面。
垫高物体后必须重新视觉采样与规划；物体底面高度不等于几何中心或 TCP 高度，工具仍需通过碰撞检查。

实时双画面已恢复：左侧分割，右侧云端位姿叠加图、几何中心坐标和采集年龄。
单工作线程推理时主线程继续采集显示，保持单目标检查；`R` 重初始化，`Q`/Esc 退出整个会话。
`--no-display` 可关闭窗口。X11 设置、镜像更新与连续位姿诊断命令见主 README。
`pose_history.jsonl` 保存未经对称归一化的云端响应，供对比几何中心与 CAD 原点波动。
ROS 视觉采样使用原项目的长方体对称匹配思路：以几何中心为旋转中心，枚举四个等价朝向，
首帧匹配配置的相机参考方向，后续帧匹配首帧；平均几何中心与归一化后的旋转，再恢复物体原点。
这不会恢复印刷面的身份，真实位移和非等价旋转仍受原阈值约束。

- Python 3 `cloud_capture.py` 读取 D415，运行复制进来的 `models/box_segment.pt`，默认通过本机端口将 RGB、米制深度、内参和 mask 送到 Docker 内的 `live_pose_server.py`；`--cloud` 模式才使用 SSH 隧道。
- ROS Melodic 的 Python 2 节点读取原子更新的 JSON。每轮先等待新鲜推理，再重新启动 **20 秒采集窗口**；按本地主机采集时间去重，不重复统计同一个 JSON。
- 位置取算术平均，旋转取四元数外积特征向量平均。至少 5 个有效结果，质量字段 `quality.consistent=true`，单位 `units=m`。默认拒绝超过 5 秒的位姿、位置散布超过 3 cm、旋转散布超过 10°、多个同类目标同时出现的情况；不足时该轮失败，不自动复用上一轮。
- 矩阵链：`T_world_object = T_world_arm_base × T_arm_base_camera × T_camera_object`。`world` 到各基座由现有机器人模型读取；基座名称为配置中的 `l_elfin_base_link`、`r_elfin_base_link`，**必须与标定所用的基座坐标定义一致**。
- 视觉输入明确为 `T_camera_cad`。`T_camera_object = T_camera_cad × T_cad_object`，随后进行保持中心不变的对称匹配。当前抓取坐标与原 CAD 尺寸轴顺序一致，`T_cad_object` 为单位矩阵；不同于旧 `box3_semantic.json` 的124 mm印刷正面定义，不是修改手眼矩阵。
- `config/visual_grasp.yaml` 的左右 TCP 使用抓取物体轴：X 宽131、Y 深124、Z 高151 mm；平移默认相对几何中心。原点为底面中心。云端 `center_cad_m` 若与配置 `[0,0,0.0755]` 不符则拒绝该帧，防止使用不同 CAD。
- `T_world_grasp = T_world_object × T_object_tcp`；预抓取位置为抓取位置沿 **TCP −Z** 退回第二阶段配置距离（现有配置 6 cm），方向保持一致。ROS 会同时发布抓取和预抓取位姿；第一阶段始终使用预抓取位姿，避免第二阶段重复向物体推进。
- `left_target_xyz/right_target_xyz` 单位米、坐标系 world；`*_target_rpy_degrees` 是 ZYX 组合的 roll/pitch/yaw，单位度。视觉模式自动向 action 送入这些值，无需手工抄写或重启 roslaunch。

## 已随包复制的数据

- 左右手眼 JSON：从提供的 `.venv-live/handeye_left`、`handeye_right` 复制；左侧 convention 文本按用户确认改为 left，**数值矩阵未改动**。两份文件仍保留 `validation_failed`。
- 分割模型：从 `machine_version/runs/segment/runs/box/train01-seg/weights/best.pt` 复制。
- 手动模式保留原 **130×130×130 mm** 规划场景，不加载本视觉配置。视觉模式使用用户更正的 **宽131×深124×高151 mm**，默认接触点为宽度两侧 ±65.5 mm；尺寸来自实物/CAD 配置，不是自动测量。模型类别默认 `--class-id 0`。
- 摆放约定：131×151 mm 面朝相机，151 mm 向上、131 mm 向画面右方，124 mm 沿前后。相机可以倾斜，参考旋转仅用于选择等价轴，不强制覆盖估计角度。现场 READY 数据确认物体 +X 指向 world -X，因此本安装配置为左臂接触物体 +X 面、右臂 -X 面；每臂仍使用自己的手眼矩阵。改变相机安装或摆放后需重新核对抓取侧，不能把画面左右直接当作机械臂左右。

本地历史 JSON 的一致性检查：按当前 URDF 两基座 X=±0.7 m，左右标定推算的相机位置相差约 **7.73 cm**、方向相差 **4.93°**；该历史物体位姿经两侧标定转换后相差约 **5.31 cm**。这是两套标定的一致性差值，不是真实定位误差。按用户要求，物体一致性阈值从 5 cm 放宽到 **6 cm / 10°**，可容纳现场报告的 5.57 cm 差异；20 秒窗口的 3 cm / 10° 稳定性阈值不变。该修改不校正标定偏差，也不增加接触搜索范围。现有第二阶段接近距离为 6 cm，额外搜索配置为 2.5 cm / 12.5 s；接触控制不能补偿任意方向的横向或高度错位。

## Docker 环境与编译

默认本地推理需要把完整 `box6d` 目录复制到 Ubuntu，并设置
`export BOX6D_PATH="$HOME/box6d"`（按实际绝对路径修改）。其中必须包含
`envs/foundationpose_env.tar.gz`、`FoundationPose/live_pose_server.py`、
两个权重文件和 `datasets/box_d415/models/box3_m.obj`。首次运行时 Docker 将
conda 环境归档解包到 `foundationpose_env` 命名卷；无需宿主机虚拟环境或 SSH 密码。
具体构建和首次检查命令见[主 README](../../README.md)。

在 Ubuntu 的仓库根目录运行；Docker/Compose、X11 和双 HPS 配置沿用主 README。

```bash
python3 docker/visual.py build --nvidia
python3 docker/visual.py check --nvidia
```

`build` 构建 Melodic、Python 3.11 分割和 CUDA FoundationPose 三个镜像。视觉依赖、CPU 版 PyTorch、
RealSense SDK Python 包和分割模型都在镜像中；构建执行依赖检查及真实模型推理。
ROS 编译会重新生成 `CycleCommand.srv` 和扩展后的 `PlanPregraspToGrasp.action`。
`check` 检查 ROS 消息导入、视觉环境、模型推理和 D415 实际 RGB-D 帧，不发送机械臂运动命令。

以下 SSH 说明仅适用于显式传入 `--cloud` 的旧流程。云端仍使用原来的 `/mnt/box6d/FoundationPose/live_pose_server.py`、CAD 模型与
`/root/miniconda3/envs/foundationpose/bin/python`；本项目不重新部署这些已有云端资产。
运行时终端询问 SSH 地址、端口、用户名和隐藏输入的密码。首次连接会显示指纹供用户核对，
确认后把公钥保存到 Compose 的 `vision_known_hosts` 持久卷；主机公钥变化不会自动信任。
密码不写入文件、不进入命令行或环境变量。

## 单命令运行视觉整流程

先完成上述 build/check，然后在宿主机仓库根目录执行：

```bash
python3 docker/visual.py run \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true transport_loop:=false project_loop:=false speed_scale:=1.0
```

默认脚本先启动本地 GPU 推理容器，再启动 D415 视觉容器，等待本次新鲜且质量有效的结果，最后在 ROS 容器启动
`real_stage1234.launch target_source:=vision finish_cycle:=true`。两者共享 `/visual_data/<会话>/latest_pose.json`。
`auto_startup:=false` 保留现有驱动的启动要求，不会自动绕过机械臂上电／使能流程。
Ctrl+C 或任一进程退出时停止本次容器，不停止其他 Compose 服务。不要同时启动另一套驱动或占用相机。

将 `project_loop:=false` 改为 `project_loop:=true` 即持续执行：新 20 秒视觉采样 → RRT 到预抓取 → 五次接近 → 夹持 → 运输 → 退离 → RRT 回初始关节姿态。初始关节姿态在首次启动时保存，此后不覆盖。任一规划、反馈或执行失败停止循环，不跳过失败阶段。

## 保留手动输入

原有命令仍在已加载工作区的 Melodic 容器中使用。新增 `finish_cycle:=true` 才会在运输后退离和回初始姿态：

```bash
roslaunch dual_elfin03_bringup real_stage1234.launch \
  left_robot_ip:=192.168.1.11 right_robot_ip:=192.168.0.10 \
  velocity_scale:=0.10 auto_startup:=false command_output_enabled:=true \
  left_hps_wrench_topic:=/hps_ft060/left/wrench \
  right_hps_wrench_topic:=/hps_ft060/right/wrench \
  show_runtime_plot:=true target_source:=manual \
  left_target_xyz:='[-0.125, 0.0, 0.065]' left_target_rpy_degrees:='[0, 90, 0]' \
  right_target_xyz:='[0.125, 0.0, 0.065]' right_target_rpy_degrees:='[0, -90, 0]' \
  transport_loop:=false finish_cycle:=true project_loop:=false speed_scale:=1.0
```

保留旧闭链运输循环：`transport_loop:=true finish_cycle:=false project_loop:=false`。整流程循环要求 `transport_loop:=false finish_cycle:=true`，冲突参数会在规划前报错。手动模式的整流程循环重复同一组输入目标，假定物体回到或重新放到原位置。

## 放下、退离与回程的实现边界

保留原运输路径。当前四段位移之和为零，因此运输结束回到原抓取位置；本次没有将它改成另一个放置地点。使用者已确认终点由桌面支撑物体，代码没有额外的桌面接触传感器或自动下降阶段。

运输参考完成后，还检查实测关节速度及现有绝对／相对位姿误差容限。先基于实测姿态规划退离；成功后停用夹持导纳补偿，位置保持交给同一控制器，再沿当前各 TCP −Z 以五次多项式退离 10 cm。实际夹持力随分离释放；不是凭时间延迟认定已松开，也不包含未配置的电动夹爪开合指令。

退离保留工具姿态，不再次执行 joint_6 对准。退离和回程继续做碰撞与关节约束检查；回程用实测退离终点到初始 12 关节角重新运行原 RRT → Shortcut → 平滑 → 时间参数化流程，不倒放旧轨迹。

视觉物体更新到既有 `harvest_object` 碰撞体；放下位置根据运输前后实测／规划 TCP 变换估计，回程使用该位置。它依赖夹持中物体不滑动的假设，并不等于放下后重新视觉测量。当前场景只维护一个目标物体，不是多物体堆放建图。

## 只查看视觉与反馈

```bash
python3 docker/visual.py vision-only
# 另一宿主机终端，用启动器打印的真实 ROS 容器名进入：
docker exec -it <ROS容器名> /entrypoint.sh bash
# 以下在该容器内执行：
rosservice call /visual_grasp/sample '{}'
rostopic echo /visual_grasp/feedback
```

话题：`/object_pose_camera`、`/object_pose_left_base`、`/object_pose_right_base`、`/pregrasp_left`、`/pregrasp_right`、`/grasp_left`、`/grasp_right`。反馈 JSON 包含每轮采样起止、样本数、标定状态、world 目标 XYZ/RPY、物体碰撞位姿。

控制器状态查询：

```bash
rosservice call /dual_elfin03_cycle/command "command: 'status'"
rosservice call /dual_elfin03_cycle/command "command: 'stop'"
rostopic echo /dual_elfin03_cycle/state
```

## 验证与现场验收

本次在 Windows 完成纯算法／适配器测试、Python 编译和 XML/消息引用检查。未连接云端、D415、ROS Master 或机械臂，不能将本地测试通过等同于真机验收。

Ubuntu 上按顺序检查：

1. `python3 docker/visual.py build` 和 `python3 docker/visual.py check`；容器内执行 `rossrv show dual_elfin03_msgs/CycleCommand`。
2. `python3 docker/visual.py vision-only --nvidia` 后请求两次采样：每次均重新采集 20 秒；遮挡物体或停止本地推理服务后不得返回旧 READY 目标。核对左右 base 定义、物体尺寸、TCP 方向、world 坐标与实际场景。
3. 使用 `command_output_enabled:=false` 检查规划日志和碰撞结果。这只是禁用真机命令，实测状态不跟踪轨迹时整流程不会自动完成。
4. 首次实体执行 `project_loop:=false`，确认运输终点支撑、解除夹持补偿、双臂各退离 10 cm、回到启动关节角；查询返回 `hold`。
5. 再启用整流程循环，确认每轮取得新的 `cycle_start`，旧目标不复用；停止服务后不自动重启运动。
