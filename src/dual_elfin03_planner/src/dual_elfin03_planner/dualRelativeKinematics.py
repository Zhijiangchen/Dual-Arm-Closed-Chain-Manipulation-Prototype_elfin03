#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dual-Elfin3 relative kinematics: MATLAB -> Python / Pinocchio.

The function names, input/output order, matrices and the original
14-DOF compatibility branch are retained.  For the fixed-base 6+6 Elfin3
URDF, q must follow the Pinocchio model's configuration/joint order.

Jacobian contract: getJacobianVW returns the TCP-origin Jacobian expressed
in world-aligned axes, with rows [vx,vy,vz,wx,wy,wz].  This is the
convention required by the MATLAB relative-Jacobian formula below.
"""

from __future__ import print_function

import numpy as np
import pinocchio as pin


def dualRelativeKinematics(robot, q, leftEE, rightEE):

    q = expandArmConfiguration(robot, q)

    # P is deliberately retained: the original MATLAB function defines it
    # but does not use it in the subsequent calculation.
    P = np.block([
        [np.zeros((3, 3)), np.eye(3)],
        [np.eye(3), np.zeros((3, 3))]
    ])

    # Pinocchio counterpart of getTransform(robot,q,leftEE/rightEE).
    # These are T_world_leftTCP and T_world_rightTCP, respectively.
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)

    leftFrameId = _get_frame_id(robot.model, leftEE)
    rightFrameId = _get_frame_id(robot.model, rightEE)

    TWa = np.asarray(robot.data.oMf[leftFrameId].homogeneous,
                     dtype=float).copy()
    TWb = np.asarray(robot.data.oMf[rightFrameId].homogeneous,
                     dtype=float).copy()

    Ra = TWa[:3, :3]

    pa = TWa[:3, 3]

    pb = TWb[:3, 3]

    Ja = getJacobianVW(robot, q, leftEE)

    Jb = getJacobianVW(robot, q, rightEE)

    r = pb - pa

    Gamma = np.block([
        [np.zeros((3, 3)), skew3(r)],
        [np.zeros((3, 3)), np.zeros((3, 3))]
    ])

    Omega = np.block([
        [Ra.T, np.zeros((3, 3))],
        [np.zeros((3, 3)), Ra.T]
    ])

    Jr = np.dot(Omega, np.dot(Gamma - np.eye(6), Ja) + Jb)

    # MATLAB: Tab = TWa \ TWb;
    Tab = np.linalg.solve(TWa, TWb)

    return Tab, Jr, TWa, TWb, Ja, Jb


def expandArmConfiguration(robot, q):

    q = np.asarray(q, dtype=float).reshape(-1)

    # MATLAB: home=homeConfiguration(robot);
    home = np.asarray(pin.neutral(robot.model), dtype=float).reshape(-1)

    n = home.size

    if q.size == n:

        qFull = q.copy()

    elif q.size == 14 and n >= 16:

        qFull = home.copy()

        # MATLAB: qFull(3:16)=q;  (one-based, inclusive)
        qFull[2:16] = q

    else:

        raise ValueError(
            u'dualRelativeKinematics:ConfigurationDimension: '
            u'q必须是14维规划构型或%d维完整构型。' % n
        )

    # Fixed-base Elfin3 uses one configuration coordinate per velocity
    # coordinate.  This check prevents silently indexing a different type
    # of model (e.g. a free-flyer with nq != nv) as a 12-DOF arm.
    if robot.model.nq != robot.model.nv:
        raise ValueError(
            u'dualRelativeKinematics:UnsupportedConfiguration: '
            u'当前函数要求Pinocchio模型nq==nv；实际nq=%d, nv=%d。'
            % (robot.model.nq, robot.model.nv)
        )

    return qFull


def getJacobianVW(robot, q, eeName):
    """Return the world-aligned TCP-origin Jacobian in [v; omega] order.

    MATLAB geometricJacobian is [omega; v], while the original function
    calls the project-specific getJacobianVW.  This replacement supplies
    the [v; omega] convention used by the original Gamma expression.
    LOCAL_WORLD_ALIGNED expresses both components in world-aligned axes
    while retaining the TCP frame's origin as the velocity reference.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    frameId = _get_frame_id(robot.model, eeName)

    pin.computeJointJacobians(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)

    J = np.asarray(
        pin.getFrameJacobian(
            robot.model,
            robot.data,
            frameId,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ),
        dtype=float
    ).copy()

    if J.shape != (6, robot.model.nv):
        raise ValueError(
            u'getJacobianVW:UnexpectedJacobianSize: '
            u'期望形状(6,%d)，实际为%s。' % (robot.model.nv, J.shape)
        )

    # Pinocchio Motion / Jacobian order is already [linear; angular],
    # so do not apply the unused MATLAB P permutation a second time.
    return J


def skew3(r):
    """Return [r]x such that dot(skew3(r), omega) == r x omega."""
    r = np.asarray(r, dtype=float).reshape(-1)
    if r.size != 3:
        raise ValueError(u'skew3:InputDimension: r必须为3维向量。')
    return np.array([
        [0.0, -r[2], r[1]],
        [r[2], 0.0, -r[0]],
        [-r[1], r[0], 0.0]
    ], dtype=float)


def _get_frame_id(model, frameName):
    frameName = str(frameName)
    frameId = int(model.getFrameId(frameName))
    if frameId >= model.nframes or model.frames[frameId].name != frameName:
        raise ValueError(
            u'dualRelativeKinematics:MissingFrame: '
            u'机器人模型中没有找到Frame：%s' % frameName
        )
    return frameId
