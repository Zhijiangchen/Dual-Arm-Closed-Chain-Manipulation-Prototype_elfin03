#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MATLAB rm75_fk -> Python / Pinocchio.

The original function name and result field names are retained because
assess_harvest_workspace_prior.py already calls rm75_fk(cfg, q).
This module uses the 12-DOF Dual-Elfin3 configuration supplied by cfg.
"""
from __future__ import print_function

import numpy as np
import pinocchio as pin

from .config_node import ConfigNode
from .collision_utils import frame_parent_joint


def rm75_fk(cfg, q):
    # RM75_FK RM75双臂正运动学统一接口。
    #
    # 输入：
    #   cfg  - rm75_config生成的配置
    #   q    - 1×12或12×1关节角，排列为[left(1:6),right(1:6)]
    #
    # 输出result：
    #   TWorldBase
    #   TWorldLeftTCP,  TWorldRightTCP
    #   TBaseLeftTCP,   TBaseRightTCP
    #   left/rightPositionWorld, left/rightRPYWorld
    #   left/rightCompositionError
    #
    # 坐标约定：
    #   TWorldTCP = TWorldBase*TBaseTCP
    #   这里的world是rigidBodyTree真正的BaseName。

    q = np.asarray(q, dtype=float).reshape(-1, order='F')

    if q.size != cfg.nq:
        raise ValueError(
            u'rm75_fk:ConfigurationDimension: '
            u'q必须包含%d个关节角，当前为%d个。' % (cfg.nq, q.size))

    if np.any(~np.isfinite(q)):
        raise ValueError(
            u'rm75_fk:NonFiniteConfiguration: q包含NaN或Inf。')

    robotRootName = _robot_root_body_name(cfg.robot.model)

    if robotRootName != str(cfg.worldName):
        raise ValueError(
            u'elfin3_fk:WorldNameMismatch: '
            u'cfg.worldName=%s，但rigidBodyTree.BaseName=%s。' %
            (str(cfg.worldName), robotRootName))

    # rigidBodyTree包含头部和轮组共28个活动关节；规划向量只覆盖3:16。
    # 注：上面是原 MATLAB 文件的历史注释；当前 Elfin3 用配置文件中的
    #     0-based planningToRobotIndices 将 12 维规划状态嵌入 Pinocchio q。
    qRobot = np.asarray(
        cfg.robotReferenceConfiguration, dtype=float
    ).reshape(-1, order='F').copy()
    planningToRobotIndices = np.asarray(
        cfg.planningToRobotIndices, dtype=int
    ).reshape(-1, order='F')
    if (qRobot.size != cfg.robot.model.nq or
            planningToRobotIndices.size != cfg.nq or
            np.any(planningToRobotIndices < 0) or
            np.any(planningToRobotIndices >= qRobot.size) or
            np.unique(planningToRobotIndices).size != cfg.nq):
        raise ValueError(
            u'rm75_fk:ConfigurationMapping: '
            u'规划关节映射与Pinocchio机器人完整构型不一致。')
    qRobot[planningToRobotIndices] = q

    # 不指定参考坐标系时，getTransform返回TCP相对于树根world的位姿。
    # 对应 Pinocchio: forwardKinematics + updateFramePlacements + data.oMf。
    pin.forwardKinematics(cfg.robot.model, cfg.robot.data, qRobot)
    pin.updateFramePlacements(cfg.robot.model, cfg.robot.data)

    TWorldLeftTCP = _get_transform(cfg.robot, cfg.leftEEName)
    TWorldRightTCP = _get_transform(cfg.robot, cfg.rightEEName)

    TWorldBase = _get_transform(cfg.robot, cfg.baseName)

    # MATLAB getTransform(robot,q,body,base) = inv(TWorldBase)*TWorldBody。
    TBaseLeftTCP = np.linalg.solve(TWorldBase, TWorldLeftTCP)
    TBaseRightTCP = np.linalg.solve(TWorldBase, TWorldRightTCP)

    leftCompositionError = np.linalg.norm(
        TWorldLeftTCP - np.dot(TWorldBase, TBaseLeftTCP), ord='fro')
    rightCompositionError = np.linalg.norm(
        TWorldRightTCP - np.dot(TWorldBase, TBaseRightTCP), ord='fro')

    if max(leftCompositionError, rightCompositionError) > 1e-9:
        raise ValueError(
            u'rm75_fk:TransformCompositionFailure: '
            u'双臂世界位姿与基座位姿合成不一致，最大误差为%.3e。' %
            max(leftCompositionError, rightCompositionError))

    result = ConfigNode()
    result.q = q.copy()
    result.worldName = str(cfg.worldName)
    result.baseName = str(cfg.baseName)
    result.leftEEName = str(cfg.leftEEName)
    result.rightEEName = str(cfg.rightEEName)
    result.qRobot = qRobot.copy()

    result.TWorldBase = TWorldBase
    result.TBaseLeftTCP = TBaseLeftTCP
    result.TBaseRightTCP = TBaseRightTCP
    result.TWorldLeftTCP = TWorldLeftTCP
    result.TWorldRightTCP = TWorldRightTCP

    result.leftPositionWorld = TWorldLeftTCP[0:3, 3].copy()
    result.rightPositionWorld = TWorldRightTCP[0:3, 3].copy()
    result.leftRPYWorld = rotationToRPY(TWorldLeftTCP[0:3, 0:3])
    result.rightRPYWorld = rotationToRPY(TWorldRightTCP[0:3, 0:3])

    result.leftPositionBase = TBaseLeftTCP[0:3, 3].copy()
    result.rightPositionBase = TBaseRightTCP[0:3, 3].copy()
    result.leftRPYBase = rotationToRPY(TBaseLeftTCP[0:3, 0:3])
    result.rightRPYBase = rotationToRPY(TBaseRightTCP[0:3, 0:3])

    result.leftCompositionError = float(leftCompositionError)
    result.rightCompositionError = float(rightCompositionError)

    # 兼容只读取单臂字段的旧显示代码；这些别名明确对应左臂。
    result.TBaseTCP = TBaseLeftTCP.copy()
    result.TWorldTCP = TWorldLeftTCP.copy()
    result.positionWorld = result.leftPositionWorld.copy()
    result.rpyWorld = result.leftRPYWorld.copy()
    result.positionBase = result.leftPositionBase.copy()
    result.rpyBase = result.leftRPYBase.copy()
    result.compositionError = float(leftCompositionError)

    return result


def rotationToRPY(rotationMatrix):
    # MATLAB rotm2eul(...,"ZYX")返回[yaw,pitch,roll]。

    # Pinocchio matrixToRpy()直接返回[roll,pitch,yaw]，所以不再反转行序。
    yawPitchRoll = np.asarray(
        pin.rpy.matrixToRpy(np.asarray(rotationMatrix, dtype=float)),
        dtype=float
    ).reshape(-1)

    rpy = np.array([
        yawPitchRoll[0],
        yawPitchRoll[1],
        yawPitchRoll[2]
    ], dtype=float)

    return rpy


def _robot_root_body_name(model):
    """Identify the original URDF root BODY, not Pinocchio's 'universe'."""
    root_bodies = [
        str(frame.name) for frame in model.frames
        if frame.type == pin.FrameType.BODY and frame_parent_joint(frame) == 0
    ]
    if not root_bodies:
        raise ValueError(
            u'elfin3_fk:WorldNameMismatch: '
            u'Pinocchio模型中未找到URDF根BODY frame。')
    return root_bodies[0]


def _get_transform(robot, body_name):
    body_name = str(body_name)
    matching_ids = [
        i for i, frame in enumerate(robot.model.frames)
        if frame.type == pin.FrameType.BODY and frame.name == body_name
    ]
    if len(matching_ids) != 1:
        raise ValueError(
            u'rm75_fk:MissingBodyFrame: '
            u'机器人模型中未找到唯一的BODY frame：%s。' % body_name)
    return np.asarray(
        robot.data.oMf[matching_ids[0]].homogeneous, dtype=float
    ).copy()


# 当前工程统一名称；保留 MATLAB 历史 rm75_fk 入口但模型始终为 Elfin03。
e03_fk = rm75_fk
dual_elfin03_fk = rm75_fk
au_i5_fk = rm75_fk
