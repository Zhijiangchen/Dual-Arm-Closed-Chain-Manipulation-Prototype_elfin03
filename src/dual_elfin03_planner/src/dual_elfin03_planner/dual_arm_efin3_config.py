#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Load the MATLAB-equivalent dual-Elfin3 YAML configuration.

Static numbers and original comments live in dual_arm_efin3_config.yaml.
This module performs the operations that YAML cannot represent:
  - load the actual URDF / Pinocchio RobotWrapper;
  - establish a verified 0-based planning -> Pinocchio-q mapping;
  - apply one world assembly SE(3) to BOTH fixed world-to-base joints;
  - generate the conditionally enabled harvest collision box;
  - recompute dependent configuration fields; and
  - validate the original numerical/configuration contracts.

The original URDF is never overwritten. The generated temporary URDF is removed
immediately after the RobotWrapper finishes loading it.
"""
from __future__ import print_function
import io
import copy
import math
import os
import shutil
import tempfile
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import yaml
import pinocchio as pin

from .config_node import ConfigNode
from .loadefin3robot import loadefin3robot


class AttrDict(ConfigNode):
    """Support original cfg.foo.bar syntax while retaining dict behavior."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        ConfigNode.__setattr__(self, name, value)

    def deep_update(self, mapping):
        """Recursively apply a caller override without replacing siblings."""
        for key, value in mapping.items():
            if (key in self and isinstance(self[key], AttrDict) and
                    isinstance(value, dict)):
                self[key].deep_update(value)
            else:
                self[key] = _to_attr(copy.deepcopy(value))
        return self


def _to_attr(value):
    if isinstance(value, dict):
        return AttrDict((key, _to_attr(x)) for key, x in value.items())
    if isinstance(value, list):
        return [_to_attr(x) for x in value]
    return value


def _vector(value, n, name):
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != n or not np.isfinite(array).all():
        raise ValueError(u'%s必须是有限%d维向量。' % (name, n))
    return array


def poseFromXYZRPY(xyz, rpy):
    # R = Rz(yaw)*Ry(pitch)*Rx(roll)
    # T把局部坐标中的点变换到父坐标系中
    xyz = _vector(xyz, 3, 'xyz')
    rpy = _vector(rpy, 3, 'rpy')
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
    Ry = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]])
    Rz = np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = np.dot(np.dot(Rz, Ry), Rx)
    T[:3, 3] = xyz
    return T


def _matrix_to_rpy(R):
    """Inverse of Rz(yaw)*Ry(pitch)*Rx(roll) for URDF <origin>."""
    pitch = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    if abs(math.cos(pitch)) > 1e-12:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return np.array([roll, pitch, yaw])


def _urdf_path():
    thisFolder = os.path.dirname(os.path.abspath(__file__))
    package_root = os.path.abspath(os.path.join(
        thisFolder, os.pardir, os.pardir))
    workspace_src = os.path.dirname(package_root)
    return os.path.normpath(os.path.join(
        workspace_src, 'dual_elfin03_description',
        'urdf', 'dual_arm_elfin3.urdf'))


def _default_yaml_path():
    thisFolder = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(
        thisFolder, os.pardir, os.pardir, 'config',
        'dual_arm_efin3_config.yaml'))


def load_config_yaml(yaml_path=None):
    """Load the data-only configuration used by the MATLAB conversion."""
    yaml_path = _default_yaml_path() if yaml_path is None else yaml_path
    yaml_path = os.path.abspath(os.path.expanduser(str(yaml_path)))
    if not os.path.isfile(yaml_path):
        raise IOError(u'找不到配置文件：%s' % yaml_path)
    with io.open(yaml_path, 'r', encoding='utf-8') as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(u'配置 YAML 顶层必须是映射。')
    cfg = _to_attr(raw)
    cfg.configFile = yaml_path
    return cfg


def _urdf_root_name(urdf_file):
    root = ET.parse(urdf_file).getroot()
    links = set(x.get('name') for x in root.findall('link'))
    children = set(x.get('link') for x in root.findall('./joint/child'))
    roots = sorted(links.difference(children))
    if len(roots) != 1:
        raise ValueError(u'URDF根连杆必须唯一，实际为：%s' % roots)
    return roots[0]


def _frame_id(robot, body_name):
    # Pinocchio keeps fixed URDF links as BODY frames, even if they have no
    # independent moving joint. Never confuse a frame index with a joint ID.
    ids = [i for i, frame in enumerate(robot.model.frames)
           if frame.name == body_name and frame.type == pin.FrameType.BODY]
    if len(ids) != 1:
        raise ValueError(u'URDF中没有找到唯一的BODY frame：%s' % body_name)
    return ids[0]


def _world_transform(robot, q, body_name):
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    return np.asarray(robot.data.oMf[_frame_id(robot, body_name)].homogeneous).copy()


def _set_world_model_contract(cfg):
    """Expose the common world/model fields without changing dual-arm frames.

    In this URDF the Pinocchio model root is the URDF ``world`` link.  The
    optional assembly transform is applied to both fixed arm-base joints, as in
    MATLAB, so world->model and world->baseName (the documented world alias)
    remain identity.  The actual arm mounts stay in TWorldLeft/RightBase.
    """
    identity = np.eye(4, dtype=float)
    cfg.frames.TWorldModel = identity.copy()
    cfg.frames.TModelWorld = identity.copy()
    cfg.frames.TWorldBase = identity.copy()
    cfg.frames.TModelBase = identity.copy()
    if cfg.robot is not None:
        cfg.frames.worldMModel = cfg.robot.world_M_model
        cfg.frames.modelMWorld = cfg.robot.world_M_model.inverse()
        cfg.frames.worldMBase = cfg.robot.world_M_model
        cfg.frames.modelMBase = cfg.robot.world_M_model.inverse()


def _urdf_with_new_fixed_mounts(urdf_file, body_to_world_transform):
    """Return (temporary_directory, rewritten_urdf_path) without editing URDF.

    Adjust the fixed URDF joints rather than changing BODY-frame placement only:
    with Pinocchio, the latter would NOT relocate descendant moving joints.
    """
    tree = ET.parse(urdf_file)
    root = tree.getroot()
    # Exactly the original two replaceFixedJointTransform operations, but
    # performed on the temporary URDF representation before Pinocchio reload.
    for body_name, T in body_to_world_transform.items():
        replaceFixedJointTransform(tree, body_name, T)

    # Moving an URDF from its original directory would otherwise break mesh
    # filenames relative to its original file, so absolutize those references.
    original_dir = os.path.dirname(os.path.abspath(urdf_file))
    for mesh in root.findall('.//mesh'):
        filename = mesh.get('filename')
        if filename and not (filename.startswith('package://') or
                             filename.startswith('file://') or
                             os.path.isabs(filename)):
            mesh.set('filename', os.path.normpath(os.path.join(original_dir, filename)))

    temporary_dir = tempfile.mkdtemp(prefix='dual_elfin3_urdf_')
    rewritten_urdf = os.path.join(temporary_dir, 'dual_arm_elfin3.urdf')
    try:
        tree.write(rewritten_urdf, encoding='utf-8', xml_declaration=True)
    except Exception:
        shutil.rmtree(temporary_dir)
        raise
    return temporary_dir, rewritten_urdf


def replaceFixedJointTransform(robot, bodyName, TParentChild):
    # REPLACEFIXEDJOINTTRANSFORM 修改某个 fixed body 相对父节点的固定变换。
    # robot is an XML ElementTree of the temporary URDF. Pinocchio collapses
    # fixed joints; changing only BODY-frame placement cannot move descendants.
    # Call once for each arm, then reload the modified temporary URDF.
    root = robot.getroot()
    matches = []
    for joint in root.findall('joint'):
        child = joint.find('child')
        if child is not None and child.get('link') == bodyName:
            matches.append(joint)
    if len(matches) != 1:
        raise ValueError(u'URDF中不存在唯一的%s固定安装关节。' % bodyName)
    oldJoint = matches[0]
    parent = oldJoint.find('parent')
    if (oldJoint.get('type') != 'fixed' or parent is None or
            parent.get('link') != 'world'):
        raise ValueError(u'刚体%s连接到父节点的关节不是world的fixed子关节。' % bodyName)
    new_origin = oldJoint.find('origin')
    if new_origin is None:
        new_origin = ET.SubElement(oldJoint, 'origin')
    new_origin.set('xyz', ' '.join('%.17g' % x for x in TParentChild[:3, 3]))
    new_origin.set('rpy', ' '.join('%.17g' % x for x in
                                  _matrix_to_rpy(TParentChild[:3, :3])))



def _set_dependent_values(cfg):
    """Translate the original MATLAB cfg.* derived assignments in source order."""
    cfg.baseName = cfg.worldName
    cfg.bodyBaseName = cfg.worldName
    cfg.baseNames = [cfg.leftBaseName, cfg.rightBaseName]
    cfg.baseBodyNames = [cfg.leftBaseBodyName, cfg.rightBaseBodyName]
    cfg.flangeName = cfg.leftFlangeName
    cfg.eeName = cfg.leftEEName
    cfg.jointNames = list(cfg.leftJointNames) + list(cfg.rightJointNames)

    cfg.qMin = _vector(cfg.qMin, cfg.nq, 'qMin')
    cfg.qMax = _vector(cfg.qMax, cfg.nq, 'qMax')
    cfg.qdMax = _vector(cfg.qdMax, cfg.nq, 'qdMax')
    cfg.tauMax = _vector(cfg.tauMax, cfg.nq, 'tauMax')
    cfg.qHome = _vector(cfg.qHome, cfg.nq, 'qHome')
    cfg.qPlanningStart = cfg.qHome.copy()
    cfg.manufacturer.jointLower = cfg.qMin[:cfg.nqPerArm].copy()
    cfg.manufacturer.jointUpper = cfg.qMax[:cfg.nqPerArm].copy()
    cfg.manufacturer.jointVelocityMax = cfg.qdMax[:cfg.nqPerArm].copy()
    cfg.manufacturer.jointEffortMax = cfg.tauMax[:cfg.nqPerArm].copy()
    cfg.manufacturer.workspaceCenterBodies = [
        cfg.manufacturer.leftWorkspaceCenterBody,
        cfg.manufacturer.rightWorkspaceCenterBody]
    cfg.manufacturer.leftWorkspaceAxisBody = cfg.leftBaseName
    cfg.manufacturer.rightWorkspaceAxisBody = cfg.rightBaseName
    cfg.manufacturer.workspaceAxisBodies = [cfg.leftBaseName, cfg.rightBaseName]
    cfg.manufacturer.workspaceCenterBody = cfg.manufacturer.leftWorkspaceCenterBody

    cfg.toolLength = float(cfg.toolLength)
    cfg.toolCollision.length = cfg.toolLength
    cfg.toolCollision.radius = max(
        float(cfg.toolGeometry.ftRadius),
        math.hypot(cfg.toolGeometry.plateSize[0] / 2.,
                   cfg.toolGeometry.plateSize[1] / 2.))

    cfg.positionSafetyMargin = _vector(
        cfg.positionSafetyMargin, cfg.nq, 'positionSafetyMargin')
    cfg.qPlanMin = cfg.qMin + cfg.positionSafetyMargin
    cfg.qPlanMax = cfg.qMax - cfg.positionSafetyMargin
    cfg.qdPlanMax = float(cfg.velocitySafetyFactor) * cfg.qdMax
    cfg.qddSoftMax = cfg.qdPlanMax / float(cfg.velocityRampTime)
    cfg.ik.positionTolerance = cfg.positionTolerance
    cfg.ik.orientationTolerance = cfg.orientationTolerance
    cfg.ik.jointTolerance = cfg.jointTolerance
    cfg.rrt.timeBudget = cfg.planning.rrtTime
    cfg.rrt.preferredGoalCandidateCount = cfg.ik.maxGoalCandidates
    cfg.rrt.maxGoalCandidates = cfg.ik.maxGoalCandidates
    jointRange = cfg.qPlanMax - cfg.qPlanMin
    cfg.rrt.distanceWeight = 1. / np.square(jointRange)
    cfg.trajectory.sampleTime = cfg.controlPeriod
    cfg.rrt.guideConfigurations = np.asarray(
        cfg.rrt.guideConfigurations, dtype=float).reshape(-1, cfg.nq)
    cfg.rrt.startRetractionOffsets = np.asarray(
        cfg.rrt.startRetractionOffsets, dtype=float).reshape(-1, cfg.nq)
    cfg.ik.localApproachTiltPairs = np.asarray(
        cfg.ik.localApproachTiltPairs, dtype=float).reshape(-1, 2)
    cfg.postprocess.smoothingRefinementFactors = np.asarray(
        cfg.postprocess.smoothingRefinementFactors, dtype=float).reshape(-1)
    cfg.collision.allowedPairs = np.asarray(
        cfg.collision.allowedPairs, dtype=object).reshape(-1, 2)
    cfg.collision.allowedBaseContactBodies = list(cfg.baseBodyNames)
    cfg.collision.allowedBaseContactBodyName = cfg.leftBaseBodyName
    cfg.environment.table.frame = cfg.worldName
    cfg.environment.pedestal.frame = cfg.worldName
    cfg.environment.pedestal.xyz = [
        0., 0., -0.065 - cfg.environment.pedestal.size[2]/2.]
    cfg.environment.mountingMode = cfg.mountingMode
    cfg.collision.usePedestal = cfg.mountingMode == 'pedestal'
    if cfg.collision.usePedestal:
        cfg.collision.allowedBaseContactObjects = [
            'pedestal', 'table', 'left\\_box', 'right\\_post']
    else:
        cfg.collision.allowedBaseContactObjects = [
            'table', 'left\\_box', 'right\\_post']
    cfg.environment.table.topZ = (
        cfg.environment.table.xyz[2] + cfg.environment.table.size[2]/2.)

    # Box 3 source expression is kept EXACTLY, including its original sign.
    rearDepth, rearWidth, rearHeight = cfg.environment.boxes[2].size
    rearFrontClearance = 0.5*cfg.environment.pedestal.size[0] + 0.03
    rearFrontXWorld = -rearFrontClearance
    cfg.environment.boxes[2].xyz = [
        -(rearFrontXWorld - 0.5*rearDepth), 0., 0.5*rearHeight]

    # Reuse the existing generic collision-box pipeline.  This does not add a
    # second collision algorithm: obstacle_create will place this object in
    # obstacle.env together with the table and the other configured boxes.
    cfg.environment.boxes = list(cfg.environment.boxes[:3])
    for box in cfg.environment.boxes:
        box.frame = cfg.worldName
    cfg.environment.harvestRegion.frame = cfg.worldName
    if (cfg.environment.harvestRegion.enabled and
            cfg.environment.harvestRegion.collisionEnabled):
        harvest = cfg.environment.harvestRegion
        cfg.environment.boxes.append(AttrDict({
            'name': 'harvest_object', 'enabled': True,
            'frame': harvest.frame, 'type': 'box',
            'size': list(harvest.size), 'xyz': list(harvest.xyz),
            'rpy': list(harvest.rpy),
            'safetyMargin': list(harvest.safetyMargin)}))

    cfg.harvest.toolSurfaceClearance = (
        cfg.toolCollision.radius + max(cfg.environment.boxes[0].safetyMargin))
    cfg.harvest.tcpMin = (np.asarray(cfg.harvest.cropMin, dtype=float) +
        np.asarray([cfg.harvest.toolSurfaceClearance, 0.,
                    cfg.harvest.toolSurfaceClearance]))
    cfg.harvest.tcpMax = np.asarray(cfg.harvest.cropMax, dtype=float).copy()
    cfg.harvest.certifiedConnectedTcpMin = np.asarray([
        -0.5, 0.075, cfg.harvest.tcpMin[2]], dtype=float)
    cfg.harvest.certifiedConnectedTcpMax = cfg.harvest.tcpMax.copy()


def apply_robot_joint_limits(robot, joint_names, q_min, q_max):
    """Apply the planning limits to the matching Pinocchio scalar joints."""
    for name, lower, upper in zip(joint_names, q_min, q_max):
        joint_id = int(robot.model.getJointId(str(name)))
        if joint_id <= 0 or joint_id >= robot.model.njoints:
            raise ValueError(u'Pinocchio中不存在关节：%s' % name)
        joint = robot.model.joints[joint_id]
        if joint.nq != 1:
            raise ValueError(u'关节%s不是1维位置关节。' % name)
        robot.model.lowerPositionLimit[joint.idx_q] = float(lower)
        robot.model.upperPositionLimit[joint.idx_q] = float(upper)


def _load_robot_from_yaml(cfg, urdf_file):
    """The only model-loading route: YAML -> loadefin3robot -> Pinocchio."""
    model = cfg.robotModel
    return loadefin3robot(
        urdf_path=urdf_file,
        description_package=str(model.descriptionPackage),
        urdf_relative_path=str(model.urdfRelativePath),
        flange_frame_name=str(cfg.leftFlangeName),
        gripper_length=float(model.gripperLength),
        gripper_width=float(model.gripperWidth),
        gripper_height=float(model.gripperHeight),
        gripper_body_frame_name=str(model.gripperBodyFrameName),
        tcp_frame_name=str(cfg.leftEEName),
        use_urdf_tcp_if_available=bool(model.useUrdfTcpIfAvailable),
        add_virtual_gripper_if_missing=bool(model.addVirtualGripperIfMissing),
        load_visual_model=bool(model.loadVisualModel),
        load_collision_model=bool(model.loadCollisionModel),
        add_all_collision_pairs=bool(model.addAllCollisionPairs),
        verbose=False)


def _build_kinematics(cfg, urdf_file):
    # =========================================================
    # 4. 加载机器人模型
    # =========================================================
    cfg.robot = _load_robot_from_yaml(cfg, urdf_file)
    apply_robot_joint_limits(cfg.robot, cfg.jointNames, cfg.qMin, cfg.qMax)
    if (not cfg.robot.model.existFrame(cfg.leftEEName) or
            not cfg.robot.model.existFrame(cfg.rightEEName)):
        raise ValueError(u'URDF中的TCP名称与cfg配置不一致。')
    if _urdf_root_name(urdf_file) != cfg.worldName:
        raise ValueError(u'Dual-Elfin3模型根坐标系应为%s。' % cfg.worldName)

    # 12 DOF 双臂模型不再有 RM75 的头部、轮组等额外活动关节。
    cfg.robotReferenceConfiguration = np.asarray(
        pin.neutral(cfg.robot.model), dtype=float).reshape(-1)
    cfg.robotConfigurationCount = cfg.robotReferenceConfiguration.size
    if cfg.robotConfigurationCount != cfg.nq:
        raise ValueError(u'Dual-Elfin3应包含%d个活动关节，当前为%d个。' %
                         (cfg.nq, cfg.robotConfigurationCount))

    # 从 Pinocchio 实际读取活动关节顺序，建立“规划向量 -> robot q”映射。
    # Do NOT assume URDF/Pinocchio and planning order happen to match.
    model = cfg.robot.model
    activeJointNames = [model.names[i] for i in range(1, model.njoints)]
    cfg.robotActiveJointNames = list(activeJointNames)
    q_indices = []
    for joint_name in cfg.jointNames:
        matches = [i for i in range(1, model.njoints)
                   if model.names[i] == joint_name]
        if len(matches) != 1:
            raise ValueError(u'Pinocchio中没有找到唯一的活动关节：%s' % joint_name)
        joint = model.joints[matches[0]]
        if joint.nq != 1 or joint.nv != 1:
            raise ValueError(u'关节%s不是1维位置/速度关节。' % joint_name)
        q_indices.append(int(joint.idx_q))
    cfg.planningToRobotIndices = np.asarray(q_indices, dtype=int)
    if len(set(q_indices)) != cfg.nq:
        raise ValueError(u'规划关节到robot configuration的映射存在重复。')

    # =========================================================
    # 5. 整个双臂组件相对 world 的附加安装变换
    # =========================================================
    cfg.frames.worldName = cfg.worldName
    cfg.frames.baseXYZWorld = cfg.baseXYZWorld.copy()
    cfg.frames.baseRPYWorld = cfg.baseRPYWorld.copy()
    cfg.frames.TWorldAssembly = poseFromXYZRPY(
        cfg.baseXYZWorld, cfg.baseRPYWorld)
    qReference = cfg.robotReferenceConfiguration
    cfg.frames.TWorldLeftBaseNominal = _world_transform(
        cfg.robot, qReference, cfg.leftBaseName)
    cfg.frames.TWorldRightBaseNominal = _world_transform(
        cfg.robot, qReference, cfg.rightBaseName)
    TWorldLeftBaseDesired = np.dot(cfg.frames.TWorldAssembly,
                                   cfg.frames.TWorldLeftBaseNominal)
    TWorldRightBaseDesired = np.dot(cfg.frames.TWorldAssembly,
                                    cfg.frames.TWorldRightBaseNominal)

    # MATLAB replaceFixedJointTransform changes the parent->child fixed joint.
    # Rebuild a temporary URDF for non-identity transforms. This is a semantic
    # equivalent; editing Pinocchio BODY frames in place is NOT equivalent.
    if not np.array_equal(cfg.frames.TWorldAssembly, np.eye(4)):
        temp_dir, temp_urdf = _urdf_with_new_fixed_mounts(
            urdf_file, {
                cfg.leftBaseName: TWorldLeftBaseDesired,
                cfg.rightBaseName: TWorldRightBaseDesired})
        try:
            cfg.robot = _load_robot_from_yaml(cfg, temp_urdf)
            apply_robot_joint_limits(
                cfg.robot, cfg.jointNames, cfg.qMin, cfg.qMax)
        finally:
            shutil.rmtree(temp_dir)
        new_names = [cfg.robot.model.names[i]
                     for i in range(1, cfg.robot.model.njoints)]
        if new_names != activeJointNames:
            raise ValueError(u'更改安装变换后活动关节顺序发生变化。')
        qReference = np.asarray(pin.neutral(cfg.robot.model)).reshape(-1)
        cfg.robotReferenceConfiguration = qReference.copy()
        cfg.robotConfigurationCount = qReference.size

    cfg.frames.TWorldLeftBase = _world_transform(
        cfg.robot, qReference, cfg.leftBaseName)
    cfg.frames.TWorldRightBase = _world_transform(
        cfg.robot, qReference, cfg.rightBaseName)
    if np.linalg.norm(cfg.frames.TWorldLeftBase - TWorldLeftBaseDesired, ord='fro') > 1e-10:
        raise ValueError(u'world到左臂基座的固定变换设置失败。')
    if np.linalg.norm(cfg.frames.TWorldRightBase - TWorldRightBaseDesired, ord='fro') > 1e-10:
        raise ValueError(u'world到右臂基座的固定变换设置失败。')
    cfg.frames.baseSeparation = np.linalg.norm(
        cfg.frames.TWorldLeftBase[:3, 3] - cfg.frames.TWorldRightBase[:3, 3])
    _set_world_model_contract(cfg)


def validateConfig(cfg, validate_robot=True):
    # VALIDATECONFIG 检查配置字段的一致性
    nq = cfg.nq
    vectorFields = [
        'qMin', 'qMax', 'qdMax', 'qHome', 'qPlanningStart',
        'qPlanMin', 'qPlanMax', 'qdPlanMax', 'qddSoftMax']
    for fieldName in vectorFields:
        value = np.asarray(cfg[fieldName], dtype=float).reshape(-1)
        if value.size != nq:
            raise ValueError(u'cfg.%s的维数不是%d。' % (fieldName, nq))
        if not np.isfinite(value).all():
            raise ValueError(u'cfg.%s包含NaN或Inf。' % fieldName)
    if np.any(cfg.qMin >= cfg.qMax):
        raise ValueError(u'每个关节必须满足qMin < qMax。')
    if np.any(cfg.qPlanMin >= cfg.qPlanMax):
        raise ValueError(u'位置安全裕度过大，导致规划范围为空。')
    if np.any(cfg.qHome < cfg.qPlanMin) or np.any(cfg.qHome > cfg.qPlanMax):
        warnings.warn(u'qHome不在安全规划关节范围内。')
    if cfg.collision.maxJointStep <= 0:
        raise ValueError(u'maxJointStep必须大于0。')
    if cfg.collision.validationStep <= 0:
        raise ValueError(u'validationStep必须大于0。')

    planningStageTime = (cfg.planning.ikTime + cfg.planning.rrtTime +
                         cfg.planning.postProcessTime)
    if not np.isfinite(cfg.planning.totalTime) or cfg.planning.totalTime <= 0:
        raise ValueError(u'在线规划总预算必须是有限正数。')
    if planningStageTime > cfg.planning.totalTime + np.finfo(float).eps:
        raise ValueError(u'IK、RRT和后处理阶段预算之和超过totalTime。')
    if (cfg.rrt.extendStep <= 0 or cfg.rrt.minimumAdaptiveStep <= 0 or
            cfg.rrt.minimumAdaptiveStep > cfg.rrt.extendStep):
        raise ValueError(u'RRT步长必须满足0 < minimumAdaptiveStep <= extendStep。')
    guidedProbability = (
        cfg.rrt.maximumGoalBias + cfg.rrt.guideSampleRate +
        cfg.rrt.oppositeTreeSampleRate + cfg.rrt.repairSampleRate +
        cfg.rrt.informedSampleRate)
    if guidedProbability > 1 + 1e-12:
        raise ValueError(u'RRT各引导采样概率之和不能超过1。')
    if cfg.rrt.maximumGoalBias < cfg.rrt.goalBias or cfg.rrt.maximumGoalBias > 1:
        raise ValueError(u'maximumGoalBias必须位于[goalBias,1]。')
    if cfg.rrt.informedCorridorRadius <= 0 or cfg.rrt.informedCorridorRadius > 1:
        raise ValueError(u'informedCorridorRadius必须位于(0,1]。')
    if type(cfg.rrt.useDynamicDomain) is not bool:
        raise ValueError(u'cfg.rrt.useDynamicDomain必须为逻辑标量。')
    if (cfg.rrt.dynamicDomainRadius <= 0 or
            cfg.rrt.minimumDynamicDomainRadius <= 0 or
            cfg.rrt.minimumDynamicDomainRadius > cfg.rrt.dynamicDomainRadius or
            cfg.rrt.dynamicDomainShrinkFactor <= 0 or
            cfg.rrt.dynamicDomainShrinkFactor >= 1):
        raise ValueError(u'Dynamic-domain半径和收缩系数设置不一致。')
    if (type(cfg.rrt.useBridgeTest) is not bool or
            cfg.rrt.bridgeTestPeriod < 1 or
            cfg.rrt.bridgeTestPeriod != math.floor(cfg.rrt.bridgeTestPeriod) or
            cfg.rrt.bridgeTestRadius <= 0 or
            cfg.rrt.bridgeTestAttempts < 1 or
            cfg.rrt.bridgeTestAttempts != math.floor(cfg.rrt.bridgeTestAttempts)):
        raise ValueError(u'Bridge-test参数设置不一致。')
    if (cfg.rrt.bridgeFailureCooldownThreshold < 1 or
            cfg.rrt.bridgeFailureCooldownThreshold != math.floor(
                cfg.rrt.bridgeFailureCooldownThreshold) or
            cfg.rrt.bridgeCooldownMultiplier < 1 or
            cfg.rrt.bridgeCooldownMultiplier != math.floor(
                cfg.rrt.bridgeCooldownMultiplier)):
        raise ValueError(u'Bridge-test自适应冷却参数设置不一致。')
    if cfg.rrt.directEdgeTimePerGoal <= 0 or not np.isfinite(cfg.rrt.directEdgeTimePerGoal):
        raise ValueError(u'directEdgeTimePerGoal必须为有限正数。')
    if any(not np.isfinite(v) or v < 0 for v in (
            cfg.rrt.solutionImprovementTime, cfg.rrt.goalPreferenceWeight,
            cfg.rrt.tcpPathCostWeight)):
        raise ValueError(u'解改进时间、目标分支和TCP路径权重必须为有限非负数。')
    if (cfg.rrt.preferredGoalCandidateCount < 1 or
            cfg.rrt.preferredGoalCandidateCount != math.floor(
                cfg.rrt.preferredGoalCandidateCount) or
            cfg.rrt.preferredGoalSearchFraction <= 0 or
            cfg.rrt.preferredGoalSearchFraction >= 1):
        raise ValueError(u'优先目标根数量必须为正整数，搜索比例必须位于(0,1)。')
    if (cfg.ik.maxSeedConfigurations < 1 or
            cfg.ik.maxAttempts < cfg.ik.maxSeedConfigurations or
            cfg.ik.exactPoseSeedCount > cfg.ik.maxAttempts):
        raise ValueError(u'IK种子数、总尝试数和原始姿态尝试数设置不一致。')
    if (cfg.ik.maxGoalCandidates < 1 or
            cfg.ik.maxGoalCandidates != math.floor(cfg.ik.maxGoalCandidates)):
        raise ValueError(u'cfg.ik.maxGoalCandidates必须为正整数。')
    if (type(cfg.ik.useAnalyticalIK) is not bool or
            (cfg.ik.useAnalyticalIK and not cfg.ik.analyticalFunctionName) or
            cfg.ik.analyticalTimeFraction <= 0 or
            cfg.ik.analyticalTimeFraction >= 1 or
            cfg.ik.analyticalMaximumTargetVariants < 1 or
            cfg.ik.analyticalMaximumSolutionsPerVariant < 1 or
            cfg.ik.numericReserveTime <= 0 or
            cfg.ik.numericReserveTime >= cfg.planning.ikTime or
            cfg.ik.exactDuplicateTolerance <= 0):
        raise ValueError(u'解析IK优先调度参数设置不一致。')
    pinocchioNumericValues = np.asarray([
        cfg.ik.pinocchioDamping,
        cfg.ik.pinocchioIntegrationStep,
        cfg.ik.pinocchioMaximumVelocityNorm,
        cfg.ik.pinocchioStagnationTolerance], dtype=float)
    if (not np.isfinite(pinocchioNumericValues).all() or
            cfg.ik.pinocchioDamping <= 0 or
            cfg.ik.pinocchioIntegrationStep <= 0 or
            cfg.ik.pinocchioMaximumVelocityNorm <= 0 or
            cfg.ik.pinocchioStagnationTolerance < 0 or
            cfg.ik.pinocchioStagnationIterations < 1 or
            cfg.ik.pinocchioStagnationIterations != math.floor(
                cfg.ik.pinocchioStagnationIterations)):
        raise ValueError(u'Pinocchio数值IK参数设置不一致。')
    if (not np.isfinite(cfg.ik.preferredBaseBranchChange) or
            cfg.ik.preferredBaseBranchChange <= 0 or
            cfg.ik.preferredBaseBranchChange >= 2*math.pi):
        raise ValueError(u'cfg.ik.preferredBaseBranchChange必须位于(0,2*pi)。')
    if type(cfg.ik.allowEquivalentToolRoll) is not bool:
        raise ValueError(u'cfg.ik.allowEquivalentToolRoll必须为逻辑标量。')
    requiredScoreFields = [
        'jointDistance', 'jointLimit', 'poseResidual', 'orientationDeviation']
    for scoreName in requiredScoreFields:
        score = cfg.ik.score.get(scoreName)
        if not isinstance(score, (float, int)) or not np.isfinite(score) or score < 0:
            raise ValueError(u'cfg.ik.score.%s必须为有限非负标量。' % scoreName)
    if type(cfg.ik.allowAdaptiveApproach) is not bool:
        raise ValueError(u'cfg.ik.allowAdaptiveApproach必须为逻辑标量。')
    if (cfg.ik.localApproachTiltPairs.ndim != 2 or
            cfg.ik.localApproachTiltPairs.shape[1] != 2 or
            not np.isfinite(cfg.ik.localApproachTiltPairs).all()):
        raise ValueError(u'cfg.ik.localApproachTiltPairs必须是有限N×2矩阵。')
    if cfg.rrt.timeBudget > cfg.planning.rrtTime:
        raise ValueError(u'RRT内部预算不能超过规划阶段分配的rrtTime。')
    if not 0 < cfg.planning.quickProbeTimePerGoal < cfg.planning.rrtTime:
        raise ValueError(u'每个IK终点的RRT快速探测时间必须位于(0,rrtTime)内。')
    postprocessBudgets = [
        cfg.postprocess.shortcutTime,
        cfg.postprocess.rawValidationTime,
        cfg.postprocess.smoothingValidationTime,
        cfg.postprocess.finalCollisionTime,
        cfg.postprocess.minimumTailTime,
        cfg.postprocess.minimumShortcutTime,
        cfg.postprocess.minimumSmoothingTime]
    if any(not np.isfinite(v) or v <= 0 for v in postprocessBudgets):
        raise ValueError(u'路径后处理各阶段时间预算必须为有限正数。')
    if cfg.trajectory.sampleTime != cfg.controlPeriod:
        raise ValueError(u'cfg.trajectory.sampleTime必须与cfg.controlPeriod一致。')
    if (cfg.trajectory.maximumExecutionTime <= 0 or
            cfg.trajectory.desiredTime > cfg.trajectory.maximumExecutionTime +
            np.finfo(float).eps):
        raise ValueError(u'期望执行时间不能超过最大执行时间。')
    arrivalLeadArm = cfg.trajectory.arrivalLeadArm.lower()
    if (arrivalLeadArm not in ('left', 'right') or
            not np.isfinite(cfg.trajectory.arrivalLeadTime) or
            cfg.trajectory.arrivalLeadTime < 0 or
            cfg.trajectory.arrivalLeadTime > cfg.trajectory.maximumArrivalLeadTime or
            not np.isfinite(cfg.trajectory.asynchronousValidationTime) or
            cfg.trajectory.asynchronousValidationTime <= 0):
        raise ValueError(u'异步到达臂、领先时间或严格复检预算设置无效。')
    if (type(cfg.trajectory.enforceMaximumExecutionTime) is not bool or
            type(cfg.trajectory.preferTOPPRA) is not bool or
            type(cfg.trajectory.requireTOPPRA) is not bool or
            (cfg.trajectory.requireTOPPRA and not cfg.trajectory.preferTOPPRA)):
        raise ValueError(u'时间最优轨迹开关必须为逻辑标量。')
    if (type(cfg.postprocess.requireC2Cubic) is not bool or
            cfg.postprocess.maximumSmoothedLengthRatio < 1 or
            cfg.postprocess.nonlocalRepeatTolerance <= 0 or
            cfg.postprocess.smoothingRefinementFactors.size == 0 or
            not np.isfinite(cfg.postprocess.smoothingRefinementFactors).all() or
            any(v <= 0 or v > 1 for v in cfg.postprocess.smoothingRefinementFactors) or
            cfg.postprocess.smoothingRefinementFactors[0] != 1):
        raise ValueError(u'C2三次样条和平滑防环绕参数设置不一致。')
    if validate_robot:
        if cfg.robot is None:
            raise ValueError(u'validate_robot=True时必须加载Pinocchio模型。')
        if (cfg.robotConfigurationCount != np.asarray(pin.neutral(cfg.robot.model)).size or
                cfg.planningToRobotIndices.size != nq):
            raise ValueError(u'完整机器人构型与12维双臂规划映射不一致。')
        bodyNames = set(frame.name for frame in cfg.robot.model.frames
                        if frame.type == pin.FrameType.BODY)
        requiredBodies = [
            cfg.leftBaseName, cfg.rightBaseName,
            cfg.leftBaseBodyName, cfg.rightBaseBodyName,
            cfg.leftLastMovingLinkName, cfg.rightLastMovingLinkName,
            cfg.leftFlangeName, cfg.rightFlangeName,
            cfg.leftFTName, cfg.rightFTName,
            cfg.leftToolBodyName, cfg.rightToolBodyName,
            cfg.leftEEName, cfg.rightEEName]
        for body in requiredBodies:
            if body not in bodyNames:
                raise ValueError(u'机器人模型中不存在连杆：%s' % body)
        # 验证12个活动关节名称都与当前Dual-Elfin3 URDF一致。
        for joint in cfg.jointNames:
            if joint not in cfg.robotActiveJointNames:
                raise ValueError(u'机器人模型中不存在活动关节：%s' % joint)

    # 检查通用长方体障碍物配置
    # 先检查useBoxes开关是否存在
    if 'useBoxes' not in cfg.collision:
        raise ValueError(u'cfg.collision缺少useBoxes字段。')
    if cfg.collision.useBoxes:
        # 1. 检查boxes字段
        if 'boxes' not in cfg.environment:
            raise ValueError(u'cfg.collision.useBoxes=true，但cfg.environment缺少boxes字段。')
        boxes = cfg.environment.boxes
        if not boxes:
            raise ValueError(u'cfg.collision.useBoxes=true，但cfg.environment.boxes为空。')
        # 2. 逐个检查长方体
        boxNames = []
        for k, currentBox in enumerate(boxes):
            # 2.1 必要字段检查
            for field in ('name', 'size', 'xyz', 'rpy'):
                if field not in currentBox:
                    raise ValueError(u'第%d个长方体缺少字段：%s。' % (k + 1, field))
            # 2.2 名称检查
            name = currentBox.name
            if not isinstance(name, (str, bytes)) or not name.strip():
                raise ValueError(u'第%d个长方体的name必须是非空字符串。' % (k + 1))
            boxNames.append(name)
            # 2.3 enabled检查
            if 'enabled' in currentBox and type(currentBox.enabled) not in (bool,):
                if (type(currentBox.enabled) not in (int, float) or
                        not np.isfinite(currentBox.enabled) or
                        currentBox.enabled not in (0, 1)):
                    raise ValueError(u'长方体%s的enabled必须是logical标量true或false。' % name)
            # 2.4 物理尺寸检查
            boxSize = np.asarray(currentBox.size, dtype=float).reshape(-1)
            if boxSize.size != 3 or not np.isfinite(boxSize).all() or np.any(boxSize <= 0):
                raise ValueError(u'长方体%s的size必须是包含3个有限正数的向量[Lx,Ly,Lz]。' % name)
            # 2.5 中心位置检查
            xyz = np.asarray(currentBox.xyz, dtype=float).reshape(-1)
            if xyz.size != 3 or not np.isfinite(xyz).all():
                raise ValueError(u'长方体%s的xyz必须是包含3个有限数的中心坐标[x,y,z]。' % name)
            # 2.6 姿态检查
            rpy = np.asarray(currentBox.rpy, dtype=float).reshape(-1)
            if rpy.size != 3 or not np.isfinite(rpy).all():
                raise ValueError(u'长方体%s的rpy必须是包含3个有限数的向量[roll,pitch,yaw]。' % name)
            # 2.7 单个障碍物安全裕度检查
            margin = (currentBox.safetyMargin if 'safetyMargin' in currentBox else
                      cfg.collision.get('defaultBoxSafetyMargin'))
            if margin is None:
                raise ValueError(u'长方体%s没有safetyMargin，且cfg.collision中也没有defaultBoxSafetyMargin。' % name)
            margin = np.asarray(margin, dtype=float).reshape(-1)
            if margin.size == 1:
                margin = np.repeat(margin, 3)
            if margin.size != 3 or not np.isfinite(margin).all() or np.any(margin < 0):
                raise ValueError(u'长方体%s的safetyMargin必须是有限非负标量或1×3向量。' % name)
        # 3. 检查障碍物名称是否重复
        if len(set(boxNames)) != len(boxNames):
            repeatedNames = sorted(name for name in set(boxNames)
                                   if boxNames.count(name) > 1)
            raise ValueError(u'长方体障碍物名称不能重复，重复名称：%s。' %
                             u', '.join(repeatedNames))


def dual_arm_efin3_config(
        mountingMode=None, baseXYZWorld=None, baseRPYWorld=None,
        yaml_file=None, mounting_mode=None, base_xyz_world=None,
        base_rpy_world=None, yaml_path=None, urdf_path=None,
        overrides=None, load_robot_model=True, validate=True):
    """Canonical MATLAB-equivalent Dual-Elfin3 configuration entry point.

    MATLAB-style names remain accepted. The snake_case names are the ROS
    interface and select the same values; they do not create another config.
    """
    if mounting_mode is not None:
        mountingMode = mounting_mode
    if base_xyz_world is not None:
        baseXYZWorld = base_xyz_world
    if base_rpy_world is not None:
        baseRPYWorld = base_rpy_world
    if yaml_path is not None:
        yaml_file = yaml_path

    cfg = load_config_yaml(yaml_file)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise TypeError('overrides must be a dict or AttrDict.')
        cfg.deep_update(overrides)
    if mountingMode is None:
        mountingMode = cfg.mountingMode
    if baseXYZWorld is None:
        baseXYZWorld = cfg.baseXYZWorld
    if baseRPYWorld is None:
        baseRPYWorld = cfg.baseRPYWorld
    mountingMode = mountingMode.lower()
    if mountingMode not in ('pedestal', 'table'):
        raise ValueError(u'mountingMode只能是pedestal或table。')
    cfg.mountingMode = mountingMode
    cfg.baseXYZWorld = _vector(baseXYZWorld, 3, 'baseXYZWorld')
    cfg.baseRPYWorld = _vector(baseRPYWorld, 3, 'baseRPYWorld')
    robot_options = cfg.robot
    _set_dependent_values(cfg)
    if urdf_path is None:
        urdf_path = cfg.robotModel.urdfPath
    urdf_file = (_urdf_path() if urdf_path in (None, '') else
                 os.path.abspath(os.path.expanduser(str(urdf_path))))
    cfg.robotModel.urdfPath = urdf_file
    cfg.robot = None
    if load_robot_model:
        if not os.path.isfile(urdf_file):
            raise IOError(u'找不到 URDF 文件：%s' % urdf_file)
        _build_kinematics(cfg, urdf_file)
        cfg.robot.model.gravity.linear[:] = np.asarray(
            robot_options.Gravity, dtype=float)
    else:
        cfg.frames.worldName = cfg.worldName
        cfg.frames.baseXYZWorld = cfg.baseXYZWorld.copy()
        cfg.frames.baseRPYWorld = cfg.baseRPYWorld.copy()
        cfg.frames.TWorldAssembly = poseFromXYZRPY(
            cfg.baseXYZWorld, cfg.baseRPYWorld)
        _set_world_model_contract(cfg)
    if validate:
        validateConfig(cfg, validate_robot=bool(load_robot_model))
    return cfg


def config_summary(cfg):
    """JSON-safe summary used by the ROS configuration test node."""
    return {
        'version': str(cfg.version),
        'mountingMode': str(cfg.mountingMode),
        'worldName': str(cfg.worldName),
        'leftEEName': str(cfg.leftEEName),
        'rightEEName': str(cfg.rightEEName),
        'nq': int(cfg.nq),
        'jointNames': list(cfg.jointNames),
        'baseXYZWorld': cfg.baseXYZWorld.tolist(),
        'baseRPYWorld': cfg.baseRPYWorld.tolist(),
        'qPlanMin': cfg.qPlanMin.tolist(),
        'qPlanMax': cfg.qPlanMax.tolist(),
        'qdPlanMax': cfg.qdPlanMax.tolist(),
        'qddSoftMax': cfg.qddSoftMax.tolist(),
        'collisionBackend': str(cfg.collision.backend),
        'environmentBoxes': [str(box.name) for box in cfg.environment.boxes
                             if bool(box.enabled)],
    }


def refresh_allowed_base_contact_objects(cfg):
    """Refresh the MATLAB mounting-mode collision whitelist in place."""
    cfg.collision.usePedestal = cfg.mountingMode == 'pedestal'
    if cfg.collision.usePedestal:
        cfg.collision.allowedBaseContactObjects = [
            'pedestal', 'table', 'left\\_box', 'right\\_post']
    else:
        cfg.collision.allowedBaseContactObjects = [
            'table', 'left\\_box', 'right\\_post']
    return cfg.collision.allowedBaseContactObjects


# Compatibility spellings all delegate to this single implementation.
e03_config = dual_arm_efin3_config
dual_elfin03_config = dual_arm_efin3_config
validate_config = validateConfig
pose_from_xyz_rpy = poseFromXYZRPY
applyRobotJointLimits = apply_robot_joint_limits
refreshAllowedBaseContactObjects = refresh_allowed_base_contact_objects


if __name__ == '__main__':
    cfg = dual_arm_efin3_config()
    print('Dual-Elfin3 cfg OK: nq=%d, bases=%.6f m' %
          (cfg.nq, cfg.frames.baseSeparation))
    print('planningToRobotIndices:', cfg.planningToRobotIndices)
