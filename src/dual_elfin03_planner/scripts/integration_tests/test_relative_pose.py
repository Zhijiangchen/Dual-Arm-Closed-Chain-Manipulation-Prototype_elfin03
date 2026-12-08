#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐行对应 MATLAB ``test_relative_pose.m`` 的有限差分验证入口。"""
from __future__ import absolute_import, division, print_function

import os

import numpy as np
import rospy

from dual_elfin03_planner import dual_arm_efin3_config
from dual_elfin03_planner.relative_kinematics import (
    dual_relative_kinematics,
    so3_log,
)


def _optional_path_param(name):
    value = str(rospy.get_param(name, "")).strip()
    return value if value else None


def main():
    rospy.init_node("test_relative_pose", anonymous=False)

    # MATLAB: cfg=rm75_config("table",[0 0 0],deg2rad([0 0 0]));
    # 源文件中的 rm75_config 是遗留命名；实际模型按用户要求使用 Elfin03。
    cfg = dual_arm_efin3_config(
        mounting_mode="table",
        base_xyz_world=[0.0, 0.0, 0.0],
        base_rpy_world=[0.0, 0.0, 0.0],
        yaml_path=_optional_path_param("~config_file"),
        urdf_path=_optional_path_param("~urdf_file"),
        load_robot_model=True,
    )

    # MATLAB: rng(2); q=0.15*(2*rand(1,cfg.nq)-1);
    #          dq=2*rand(1,cfg.nq)-1;
    random = np.random.RandomState(2)
    q = 0.15 * (2.0 * random.rand(int(cfg.nq)) - 1.0)
    dq = 2.0 * random.rand(int(cfg.nq)) - 1.0

    relative, jacobian, _, _, _, _ = dual_relative_kinematics(
        cfg.robot, q, cfg.leftEEName, cfg.rightEEName)
    epsilon = 1.0e-7
    relative_perturbed, _, _, _, _, _ = dual_relative_kinematics(
        cfg.robot, q + epsilon * dq, cfg.leftEEName, cfg.rightEEName)
    linear_numerical = (
        relative_perturbed[:3, 3] - relative[:3, 3]) / epsilon
    rotation_delta = np.dot(
        relative_perturbed[:3, :3], relative[:3, :3].T)
    angular_numerical = so3_log(rotation_delta) / epsilon
    error_vector = np.dot(jacobian, dq) - np.concatenate(
        (linear_numerical, angular_numerical))
    error_norm = float(np.linalg.norm(error_vector))

    print("relative Jacobian finite-difference error: {:.3e}".format(error_norm))
    if not error_norm < 1.0e-5:
        raise AssertionError("Relative Jacobian validation failed.")


if __name__ == "__main__":
    main()
