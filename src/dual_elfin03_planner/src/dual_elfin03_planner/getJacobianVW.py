#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Dual-Elfin3 MATLAB getJacobianVW -> Python / Pinocchio.

输入 robot: loadefin3robot() 返回的 pinocchio.RobotWrapper。
输出 J: 6 x 12，行顺序 [linear; angular]，相对于 URDF world，
          线速度参考点为 eeName 指定的末端 Frame 原点。
"""

from __future__ import print_function

import numpy as np
import pinocchio as pin


def getJacobianVW(robot, q, eeName):
    #GETJACOBIANVW 返回[线速度;角速度]排列的几何雅可比
    #
    # 输出：
    #   J(1:3,:)  线速度雅可比
    #   J(4:6,:)  角速度雅可比

    q = np.asarray(q, dtype=float).reshape(-1, order="F")

    # geometricJacobian(robot,q,eeName) 对应：计算末端原点、世界对齐的雅可比。
    # Pinocchio 的 Jacobian 排列为 [linear; angular]。
    frameId = int(robot.model.getFrameId(str(eeName)))
    if (frameId >= robot.model.nframes or
            robot.model.frames[frameId].name != str(eeName)):
        raise ValueError(u"getJacobianVW:MissingFrame: 机器人模型中没有找到Frame：%s" % eeName)

    pin.computeJointJacobians(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    Jpin = np.asarray(
        pin.getFrameJacobian(
            robot.model,
            robot.data,
            frameId,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ),
        dtype=float
    )

    # 显式还原 MATLAB geometricJacobian 的 [angular; linear] 排列，
    # 以便下面原始 MATLAB 行切片逻辑逐项对应。
    Jmatlab = np.vstack((Jpin[3:6, :], Jpin[0:3, :]))

    # MATLAB通常返回[angular; linear]
    # MATLAB 的 [1:12] 严格对应 Python 的 [:, 0:12]，不自动补零。
    if Jmatlab.shape[1] < 12:
        raise IndexError(
            u"getJacobianVW:ConfigurationDimension: "
            u"geometricJacobian列数不足12，当前为%d。" % Jmatlab.shape[1]
        )
    Jw = Jmatlab[0:3, 0:12]
    Jv = Jmatlab[3:6, 0:12]

    # 项目统一排列：[linear; angular]
    J = np.vstack((
        Jv,
        Jw
    ))

    return J