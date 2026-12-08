#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Python / Pinocchio translation of check_goal_workspace.m.

Return fields, branch order, tolerances, segment-vs-box test and original
comments follow the MATLAB file.  The environment-box adapter accepts the
MATLAB collisionBox fields (X, Y, Z, Pose) or world-placed hpp-fcl Box objects.
"""
from __future__ import print_function

import numpy as np
try:
    import pinocchio as pin
except ImportError:
    pin = None

from .config_node import ConfigNode

AttrDict = ConfigNode


def _has_field(value, name):
    return (name in value) if isinstance(value, dict) else hasattr(value, name)


def _field(value, name):
    return value[name] if isinstance(value, dict) else getattr(value, name)


def _matrix4(value, name):
    # A Pinocchio SE3 exposes homogeneous; collisionBox.Pose is a 4x4 matrix.
    if hasattr(value, 'homogeneous'):
        value = value.homogeneous
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(u'%s必须是有限4×4变换矩阵。' % name)
    return matrix


def _world_frame_transform(cfg, body_name, q_robot=None):
    robot = cfg.robot
    if hasattr(robot, 'world_frame_placement'):
        placement = robot.world_frame_placement(q_robot, body_name)
        matrix = np.eye(4)
        matrix[:3, :3] = np.asarray(placement.rotation, dtype=float)
        matrix[:3, 3] = np.asarray(placement.translation, dtype=float).reshape(3)
        return matrix
    if pin is None:
        raise ImportError('Pinocchio Python bindings cannot be imported.')
    frame_id = int(robot.model.getFrameId(str(body_name)))
    if frame_id >= len(robot.model.frames):
        raise ValueError(u'机器人模型中不存在坐标系：%s' % body_name)
    return np.asarray(robot.data.oMf[frame_id].homogeneous, dtype=float).copy()


def _environment_box(object_):
    """Return (X,Y,Z,TWorldObject) for a box, or None for another shape.

    The original isa(object, 'collisionBox') requires an object with an
    explicitly known *world* pose.  Never silently treat a body-relative
    hpp-fcl placement as a world pose.
    """
    if all(_has_field(object_, key) for key in ('planningSize', 'TWorldObject')):
        size = np.asarray(_field(object_, 'planningSize'), dtype=float).reshape(-1)
        pose = _matrix4(_field(object_, 'TWorldObject'), 'object.TWorldObject')
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(u'环境Box的planningSize必须为3个有限正数。')
        return size, pose

    if all(_has_field(object_, key) for key in ('X', 'Y', 'Z', 'Pose')):
        if _has_field(object_, 'type') and str(_field(object_, 'type')).lower() not in (
                'box', 'collisionbox'):
            return None
        size = np.asarray([_field(object_, 'X'), _field(object_, 'Y'),
                           _field(object_, 'Z')], dtype=float)
        if not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(u'环境 collisionBox 的 X、Y、Z 必须为有限正数。')
        return (size, _matrix4(_field(object_, 'Pose'), 'object.Pose'))

    # The following two forms are Pinocchio / hpp-fcl counterparts of a
    # MATLAB collisionBox. They are accepted only if the object is a BOX.
    if _has_field(object_, 'geometry'):
        geometry = _field(object_, 'geometry')
        if type(geometry).__name__ != 'Box':
            return None
        if not hasattr(geometry, 'halfSide'):
            raise ValueError(u'hpp-fcl Box 缺少 halfSide。')
        size = 2.0 * np.asarray(geometry.halfSide, dtype=float).reshape(-1)
        if _has_field(object_, 'Pose'):
            pose = _matrix4(_field(object_, 'Pose'), 'object.Pose')
        elif _has_field(object_, 'placement'):
            # Pinocchio GeometryObject placement is parent-joint-relative.
            # It represents the world pose only for a world-anchored object.
            if _has_field(object_, 'parentJoint') and int(
                    _field(object_, 'parentJoint')) != 0:
                raise ValueError(u'环境Box的placement不是世界位姿；请提供Pose。')
            pose = _matrix4(_field(object_, 'placement'), 'object.placement')
        else:
            raise ValueError(u'环境Box缺少世界位姿Pose/placement。')
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(u'hpp-fcl Box尺寸必须为3个有限正数。')
        return size, pose

    # Optional hpp-fcl CollisionObject representation (world transform).
    if type(object_).__name__ == 'CollisionObject' and hasattr(
            object_, 'collisionGeometry'):
        geometry = object_.collisionGeometry()
        if type(geometry).__name__ != 'Box':
            return None
        size = 2.0 * np.asarray(geometry.halfSide, dtype=float).reshape(-1)
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(object_.getRotation(), dtype=float)
        pose[:3, 3] = np.asarray(object_.getTranslation(), dtype=float).reshape(3)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(u'hpp-fcl Box尺寸必须为3个有限正数。')
        return size, pose

    return None


def check_goal_workspace(cfg, obstacle, TWorldTCPGoal, armName=None):
    # CHECK_GOAL_WORKSPACE Fast necessary geometric test before IK/RRT.
    #
    # The manufacturer envelope is represented by a sphere with the coaxial
    # central cylinder removed.  The supplied goal is a TCP pose, so the
    # fixed flange-to-TCP transform is removed before testing the manufacturer
    # flange envelope.  The complete flange-to-TCP tool segment, expanded by
    # the configured tool radius, is then tested against every environment box.
    #
    # Passing this test means "geometrically possible", not guaranteed IK.
    # Orientation, joint limits, self collision and whole-arm/environment
    # collision remain the responsibility of the downstream exact checks.
    #
    # 双臂输入为4×4×2：第1页左臂，第2页右臂。每个工作空间分别以
    # l_base_link/r_base_link原点和局部+Z轴定义，不能以整机车体中心代替。

    if armName is None or len(str(armName)) == 0:
        if np.shape(TWorldTCPGoal) == (4, 4, 2):
            leftReport = check_goal_workspace(
                cfg, obstacle, TWorldTCPGoal[:, :, 0], 'left')
            rightReport = check_goal_workspace(
                cfg, obstacle, TWorldTCPGoal[:, :, 1], 'right')

            report = AttrDict()
            report.accepted = (
                leftReport.accepted and rightReport.accepted)
            report.reason = composeDualReason(
                leftReport, rightReport)
            report.classification = (
                'dual_geometric_candidate_workspace')
            report.left = leftReport
            report.right = rightReport
            report.armReports = [leftReport, rightReport]
            report.toolObstacleName = ', '.join(sorted(set([
                leftReport.toolObstacleName,
                rightReport.toolObstacleName])))
            return report
        armName = 'left'

    armName = str(armName).lower()
    if armName not in ('left', 'right'):
        raise ValueError(u'check_goal_workspace:InvalidArmName: '
                         u'armName只能是left或right。')

    # MATLAB validateattributes(... {'numeric'}, {'real','finite','size',[4,4]})
    TWorldTCPGoal_raw = np.asarray(TWorldTCPGoal)
    if (TWorldTCPGoal_raw.shape != (4, 4) or
            not np.issubdtype(TWorldTCPGoal_raw.dtype, np.number) or
            not np.isrealobj(TWorldTCPGoal_raw) or
            not np.isfinite(TWorldTCPGoal_raw).all()):
        raise ValueError(u'TWorldTCPGoal必须为实数、有限4×4矩阵。')
    TWorldTCPGoal = np.asarray(TWorldTCPGoal_raw, dtype=float)

    if armName == 'left':
        eeName = getattr(cfg, 'leftEEName', cfg.eeName)
        flangeName = getattr(cfg, 'leftFlangeName', cfg.flangeName)
        workspaceCenterBody = getattr(
            cfg.manufacturer, 'leftWorkspaceCenterBody',
            cfg.manufacturer.workspaceCenterBody)
        workspaceAxisBody = getattr(
            cfg.manufacturer, 'leftWorkspaceAxisBody', workspaceCenterBody)
    else:
        eeName = cfg.rightEEName
        flangeName = cfg.rightFlangeName
        workspaceCenterBody = (
            cfg.manufacturer.rightWorkspaceCenterBody)
        workspaceAxisBody = (
            cfg.manufacturer.rightWorkspaceAxisBody)

    if _has_field(cfg, 'robotReferenceConfiguration'):
        qRobot = np.asarray(
            cfg.robotReferenceConfiguration, dtype=float).reshape(-1).copy()
        qRobot[np.asarray(cfg.planningToRobotIndices, dtype=int)] = cfg.qHome
    else:
        qRobot = np.asarray(cfg.qHome, dtype=float).reshape(-1).copy()

    if hasattr(cfg.robot, 'model'):
        if pin is None:
            raise ImportError('Pinocchio Python bindings cannot be imported.')
        pin.forwardKinematics(cfg.robot.model, cfg.robot.data, qRobot)
        pin.updateFramePlacements(cfg.robot.model, cfg.robot.data)
    TWorldEE = _world_frame_transform(cfg, eeName, qRobot)
    TWorldFlange = _world_frame_transform(cfg, flangeName, qRobot)
    TFlangeTCP = np.linalg.solve(TWorldFlange, TWorldEE)
    TWorldFlangeGoal = np.dot(TWorldTCPGoal, np.linalg.inv(TFlangeTCP))

    TWorldCenter = _world_frame_transform(cfg, workspaceCenterBody, qRobot)
    TWorldAxis = _world_frame_transform(cfg, workspaceAxisBody, qRobot)
    TWorldWorkspace = TWorldAxis.copy()
    TWorldWorkspace[:3, 3] = TWorldCenter[:3, 3]
    TWorkspaceFlange = np.linalg.solve(TWorldWorkspace, TWorldFlangeGoal)

    flangeWorkspace = TWorkspaceFlange[:3, 3].copy()
    sphericalRadius = float(np.linalg.norm(flangeWorkspace))
    cylindricalRadius = float(np.linalg.norm(flangeWorkspace[:2]))
    outerRadius = cfg.manufacturer.maximumReach
    innerRadius = (
        cfg.manufacturer.workspaceInnerCylinderRadius)
    tolerance = 1e-9

    report = AttrDict()
    report.armName = armName
    report.eeName = str(eeName)
    report.flangeName = str(flangeName)
    report.workspaceCenterBody = str(workspaceCenterBody)
    report.workspaceAxisBody = str(workspaceAxisBody)
    report.accepted = False
    report.reason = ''
    report.classification = 'geometrically_unreachable'
    report.TWorldFlangeGoal = TWorldFlangeGoal
    report.TFlangeTCP = TFlangeTCP
    report.workspaceCenterWorld = TWorldCenter[:3, 3].copy()
    report.workspaceAxisWorld = TWorldAxis[:3, 2].copy()
    report.flangePositionWorkspace = flangeWorkspace
    report.sphericalRadius = sphericalRadius
    report.cylindricalRadius = cylindricalRadius
    report.outerRadius = outerRadius
    report.innerCylinderRadius = innerRadius
    report.toolObstacleName = ''

    if sphericalRadius > outerRadius + tolerance:
        report.reason = 'outside_manufacturer_outer_sphere'
        return report

    if cylindricalRadius < innerRadius - tolerance:
        report.reason = 'inside_manufacturer_excluded_cylinder'
        return report

    flangeWorld = TWorldFlangeGoal[:3, 3].copy()
    tcpWorld = TWorldTCPGoal[:3, 3].copy()
    toolRadius = cfg.toolCollision.radius

    if (_has_field(obstacle, 'checkEnvironment') and
            _field(obstacle, 'checkEnvironment') and
            _has_field(obstacle, 'env')):
        for objectIndex, object_ in enumerate(_field(obstacle, 'env'), start=1):
            box = _environment_box(object_)
            if box is None:
                continue

            size, TWorldObject = box
            segmentObject = transformSegmentToObject(
                flangeWorld, tcpWorld, TWorldObject)
            halfSize = 0.5 * size + toolRadius

            if segmentIntersectsBox(
                    segmentObject[0, :], segmentObject[1, :], halfSize):
                report.reason = 'goal_tool_inside_environment_obstacle'
                if (_has_field(obstacle, 'fixed') and
                        _has_field(_field(obstacle, 'fixed'), 'metadata') and
                        objectIndex <= len(_field(_field(obstacle, 'fixed'), 'metadata'))):
                    report.toolObstacleName = str(_field(
                        _field(_field(obstacle, 'fixed'), 'metadata')[objectIndex - 1],
                        'name'))
                elif _has_field(object_, 'name'):
                    report.toolObstacleName = str(_field(object_, 'name'))
                else:
                    report.toolObstacleName = (
                        'environment_object_' + str(objectIndex))
                return report

    report.accepted = True
    report.reason = 'inside_geometric_candidate_workspace'
    report.classification = 'geometrically_possible_requires_exact_ik'

    return report


def composeDualReason(leftReport, rightReport):

    if leftReport.accepted and rightReport.accepted:
        reason = 'both_arms_inside_geometric_candidate_workspace'
    elif not leftReport.accepted and not rightReport.accepted:
        reason = ('left:' + leftReport.reason +
                  '; right:' + rightReport.reason)
    elif not leftReport.accepted:
        reason = 'left:' + leftReport.reason
    else:
        reason = 'right:' + rightReport.reason

    return reason


def transformSegmentToObject(p0, p1, TWorldObject):

    TObjectWorld = np.linalg.inv(TWorldObject)
    segmentObject = np.zeros((2, 3), dtype=float)
    segmentObject[0, :] = np.dot(
        TObjectWorld, np.r_[np.asarray(p0, dtype=float), 1.0])[:3]
    segmentObject[1, :] = np.dot(
        TObjectWorld, np.r_[np.asarray(p1, dtype=float), 1.0])[:3]

    return segmentObject


def segmentIntersectsBox(p0, p1, halfSize):

    p0 = np.asarray(p0, dtype=float).reshape(3)
    p1 = np.asarray(p1, dtype=float).reshape(3)
    halfSize = np.asarray(halfSize, dtype=float).reshape(3)

    direction = p1 - p0
    tMinimum = 0.0
    tMaximum = 1.0

    for axisIndex in range(3):
        if abs(direction[axisIndex]) < 1e-12:
            if abs(p0[axisIndex]) > halfSize[axisIndex]:
                intersects = False
                return intersects
            continue

        t1 = (-halfSize[axisIndex] - p0[axisIndex]) / direction[axisIndex]
        t2 = ( halfSize[axisIndex] - p0[axisIndex]) / direction[axisIndex]
        tNear = min(t1, t2)
        tFar = max(t1, t2)
        tMinimum = max(tMinimum, tNear)
        tMaximum = min(tMaximum, tFar)

        if tMinimum > tMaximum:
            intersects = False
            return intersects

    intersects = True

    return intersects


# Python 命名入口；MATLAB 驼峰名称继续保留。
compose_dual_reason = composeDualReason
transform_segment_to_object = transformSegmentToObject
segment_intersects_box = segmentIntersectsBox
