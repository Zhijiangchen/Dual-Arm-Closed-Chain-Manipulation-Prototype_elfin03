# -*- coding: utf-8 -*-
"""
固定基座允许接触的安全快速碰撞准备器。

对应 MATLAB：prepare_collision_fast_mode.m

按 MATLAB ``copy(robot)+clearCollision(contactBody)`` 的语义复制 Pinocchio
碰撞GeometryModel，并从副本删除允许接触固定body的几何。仍保留原 MATLAB
的全部启用前提，并在参考构型比较完整后端与快速双通道，只有等价才启用。
"""
from __future__ import absolute_import, division, print_function

import copy
import numpy as np
import pinocchio as pin

from .collision_backend_check import collision_backend_check
from .collision_utils import (
    clone_geometry_model,
    frame_parent_joint,
    geometry_owner_name,
)
from .config_node import ConfigNode


def _has_active_dynamic_environment(obstacle):
    if not hasattr(obstacle, "dynamic"):
        return False
    if bool(getattr(obstacle.dynamic, "active", False)):
        return True
    return bool(getattr(obstacle.dynamic, "env", []))


def _robot_name_exists(obstacle, name):
    name = str(name)
    model = obstacle.robot.model
    names = set(str(frame.name) for frame in model.frames)
    names.update(str(item) for item in model.names)
    names.update(str(item) for item in getattr(
        obstacle, "robotCollisionBodyNames", []))
    return name in names


def _body_fixed_to_root(obstacle, name):
    model = obstacle.robot.model
    name = str(name)
    if hasattr(model, "existFrame") and model.existFrame(name):
        frame = model.frames[int(model.getFrameId(name))]
        return frame_parent_joint(frame) == 0
    if name in [str(item) for item in model.names]:
        return int(model.getJointId(name)) == 0
    return False


def _signature(result):
    return (
        bool(result.success),
        bool(result.selfCollision),
        bool(result.environmentCollision),
        bool(result.safetyDistanceViolation),
    )


def prepare_collision_fast_mode(obstacle, q_reference):
    report = ConfigNode.from_mapping({
        "requested": False,
        "enabled": False,
        "reason": "",
        "referenceCheck": {},
        "allowedContactBodyName": "",
        "allowedContactBodyNames": [],
        "fixedBodyProxyCount": 0,
        "backendMode": "",
        "equivalenceCheck": {},
        "exceptionIdentifier": "",
        "exceptionMessage": "",
    })

    if hasattr(obstacle, "fastFixedBaseContact"):
        del obstacle.fastFixedBaseContact

    allowed_objects = list(getattr(
        obstacle, "allowedBaseContactObjects", []))
    if not allowed_objects:
        report.reason = "no_allowed_base_contacts"
        return obstacle, report

    report.requested = True
    if float(getattr(obstacle, "minimumDistance", 0.0)) > 0.0:
        report.reason = "minimum_distance_requires_exhaustive_mode"
        return obstacle, report
    if bool(getattr(obstacle, "computeMinimumDistances", False)):
        report.reason = "distance_reporting_requires_exhaustive_mode"
        return obstacle, report
    if _has_active_dynamic_environment(obstacle):
        report.reason = "dynamic_environment_active"
        return obstacle, report

    if hasattr(obstacle, "allowedBaseContactBodies") and list(
            obstacle.allowedBaseContactBodies):
        body_names = [str(item) for item in obstacle.allowedBaseContactBodies]
    elif hasattr(obstacle, "allowedBaseContactBodyName"):
        body_names = [str(obstacle.allowedBaseContactBodyName)]
    else:
        body_names = ["base_link"]
    raw_body_names = body_names
    body_names = []
    for body_name in raw_body_names:
        if body_name not in body_names:
            body_names.append(body_name)
    report.allowedContactBodyNames = list(body_names)
    report.allowedContactBodyName = body_names[0]

    root_body_names = set(
        str(frame.name) for frame in obstacle.robot.model.frames
        if frame_parent_joint(frame) == 0)
    for body_name in body_names:
        if not _robot_name_exists(obstacle, body_name):
            report.reason = "allowed_contact_body_not_found:{}".format(body_name)
            return obstacle, report
        if body_name in root_body_names and body_name in ("world", "universe"):
            report.reason = "robot_tree_base_not_supported:{}".format(body_name)
            return obstacle, report
        if not _body_fixed_to_root(obstacle, body_name):
            report.reason = (
                "allowed_contact_body_is_not_fixed_to_robot_base:{}"
                .format(body_name))
            return obstacle, report

    q_reference = np.asarray(q_reference, dtype=float).reshape(-1)
    if (
        q_reference.size != int(obstacle.nq)
        or not np.all(np.isfinite(q_reference))
    ):
        report.reason = "invalid_reference_configuration"
        return obstacle, report

    # 强制完整遍历，但不计算距离。
    original_fast_environment_first = bool(getattr(
        obstacle, "fastEnvironmentFirst", True))
    strict_view = copy.copy(obstacle)
    strict_view.fastEnvironmentFirst = False
    strict_view.computeMinimumDistances = False
    reference = collision_backend_check(q_reference, strict_view)
    report.referenceCheck = reference
    if not bool(reference.success):
        report.reason = "reference_backend_failed"
        return obstacle, report
    if (
        bool(reference.selfCollision)
        or bool(reference.environmentCollision)
        or bool(reference.safetyDistanceViolation)
    ):
        report.reason = "reference_configuration_invalid"
        return obstacle, report

    # MATLAB: environmentRobot = copy(robot); clearCollision(contactBody).
    # Pinocchio中对应为复制GeometryModel，并移除允许接触固定body拥有的
    # 几何；运动学Model保持不变，Data/GeometryData必须独立创建。
    try:
        environment_robot = copy.copy(obstacle.robot)
        environment_robot.data = pin.Data(obstacle.robot.model)
        environment_model = clone_geometry_model(
            obstacle.robot.collision_model)
        removable_names = [
            str(geometry.name)
            for geometry in list(environment_model.geometryObjects)
            if geometry_owner_name(
                obstacle.robot.model, geometry) in set(body_names)
        ]
        for geometry_name in removable_names:
            environment_model.removeGeometryObject(geometry_name)
        remaining_owners = [
            geometry_owner_name(obstacle.robot.model, geometry)
            for geometry in environment_model.geometryObjects
        ]
        if any(name in body_names for name in remaining_owners):
            raise RuntimeError(
                "allowed contact body collision geometry was not cleared")
        environment_robot.collision_model = environment_model
        environment_robot.collision_data = pin.GeometryData(environment_model)
    except Exception as exc:
        report.reason = "failed_to_build_environment_robot"
        report.exceptionIdentifier = exc.__class__.__name__
        report.exceptionMessage = str(exc)
        return obstacle, report

    fast_data = ConfigNode.from_mapping({
        "enabled": True,
        "environmentRobot": environment_robot,
        "allowedContactBodyName": body_names[0],
        "allowedContactBodyNames": list(body_names),
        "allowedContactObjects": [str(item) for item in allowed_objects],
        "referenceConfiguration": q_reference.copy(),
        "originalEnvironmentObjectCount": len(obstacle.env),
        "fixedBodyProxyCount": 0,
        "environment": list(obstacle.env),
        "environmentObjectCount": len(obstacle.env),
        "exactCombinedMode": False,
        "combinedSearchMode": False,
        "staticDualPassExact": True,
        "backendMode": "exact_static_dual_pass",
        "phase": str(getattr(obstacle, "phase", "")),
    })
    obstacle.fastFixedBaseContact = fast_data
    obstacle.fastEnvironmentFirst = True

    equivalent = collision_backend_check(q_reference, obstacle)
    report.equivalenceCheck = equivalent
    report.fixedBodyProxyCount = int(fast_data.fixedBodyProxyCount)
    report.backendMode = fast_data.backendMode
    if _signature(equivalent) != _signature(reference):
        del obstacle.fastFixedBaseContact
        obstacle.fastEnvironmentFirst = original_fast_environment_first
        report.reason = "static_dual_pass_backend_not_equivalent_at_reference"
        return obstacle, report

    report.enabled = True
    report.reason = "exact_static_dual_pass_mode_enabled"
    return obstacle, report


prepareCollisionFastMode = prepare_collision_fast_mode
