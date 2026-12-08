#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Backward-compatible names for the canonical Dual-Elfin3 configuration.

The project has one configuration implementation only:
``dual_arm_efin3_config.py``. This module remains because older ROS scripts
used ``e03_config`` as an import name; it contains no independent parameters,
derived-field rules, validation, or robot-loading logic.
"""
from __future__ import absolute_import

from .dual_arm_efin3_config import (
    AttrDict,
    apply_robot_joint_limits,
    applyRobotJointLimits,
    config_summary,
    dual_arm_efin3_config,
    dual_elfin03_config,
    load_config_yaml,
    pose_from_xyz_rpy,
    poseFromXYZRPY,
    refresh_allowed_base_contact_objects,
    refreshAllowedBaseContactObjects,
    validate_config,
    validateConfig,
)


# Old function spelling, now strictly an alias (not a second implementation).
e03_config = dual_arm_efin3_config


__all__ = [
    'AttrDict',
    'apply_robot_joint_limits',
    'applyRobotJointLimits',
    'config_summary',
    'dual_arm_efin3_config',
    'dual_elfin03_config',
    'e03_config',
    'load_config_yaml',
    'pose_from_xyz_rpy',
    'poseFromXYZRPY',
    'refresh_allowed_base_contact_objects',
    'refreshAllowedBaseContactObjects',
    'validate_config',
    'validateConfig',
]
