#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
collision_backend_check.py

Python + Pinocchio + hpp-fcl conversion of the MATLAB collision backend.

Important:
- Preserve the MATLAB control-flow semantics as closely as possible.
- The exact collision pair indexing in Pinocchio differs from MATLAB
  checkCollision(), therefore pair-name bookkeeping is done explicitly.
- This module expects obstacle.robot to be the RobotWrapper returned by
  loadefin3robot().
"""

from __future__ import print_function

import numpy as np
import pinocchio as pin

from .config_node import ConfigNode
from .allowed_environment_pair_filter import (
    metadata_is_allowed_environment_pair,
    resolve_allowed_base_contact_pairs,
    resolve_allowed_environment_pairs,
)
from .collision_utils import (
    collision_result_is_collision,
    compute_pair_collision,
    compute_pair_distance,
    frame_parent_joint,
    geometry_owner_name,
    update_geometry_placements,
)

try:
    import hppfcl
except ImportError:
    hppfcl = None


def collision_backend_check(q, obstacle):
    # COLLISION_BACKEND_CHECK 单次checkCollision调用的MATLAB碰撞后端
    #
    # 默认快速模式：
    #   minimumDistance==0且computeMinimumDistances==false时，只判断碰撞，
    #   使用Exhaustive="off"提前退出。固定基座允许接触时，
    #   prepare_collision_fast_mode建立严格等价的静态双通道后端：
    #   原机器人检查自碰撞，清除固定接触体的副本检查环境碰撞。
    #
    # 距离审计模式：
    #   minimumDistance>0、computeMinimumDistances==true，或者配置了允许的
    #   基座-支撑物接触时，使用完整碰撞对遍历，同时解析自碰撞、
    #   环境碰撞和最小分离距离。

    result = ConfigNode.from_mapping({
        "success": False,
        "selfCollision": False,
        "environmentCollision": False,
        "safetyDistanceViolation": False,
        "minimumSelfDistance": float("inf"),
        "minimumEnvironmentDistance": float("inf"),
        "exceptionMessage": "",
        "exceptionIdentifier": "",
        "distanceComputed": False,
        "fastModeUsed": False,
        "fastModeExact": False,
        "rawStatus": [],
        "fastPassOrder": "",
        "classificationShortCircuited": False,
        "collidingEnvironmentPairs": [],
        "allowedBaseContactPairsRemoved": [],
        "allowedEnvironmentContactPairsRemoved": [],
        "environmentCollisionMask": None,
    })

    try:
        q = np.asarray(q, dtype=float).reshape(-1)
        robot = obstacle["robot"]
        qCollision = expandPlanningConfiguration(q, obstacle)

        # 规范化安装接触白名单：
        # 1. 支持多个机器人底座body；
        # 2. 兼容旧字段 allowedBaseContactBodyName；
        # 3. 自动过滤本次没有创建的环境对象，避免 pedestal/table 不存在时报错。
        obstacle = normalizeAllowedBaseContacts(robot, obstacle)

        checkSelf = bool(obstacle.get("SelfCollision", False))
        checkEnvironment = (
            bool(obstacle.get("checkEnvironment", False))
            and "env" in obstacle
            and len(obstacle["env"]) > 0
        )

        skippedSelfCollisions = resolveSkippedSelfCollisions(robot, obstacle)

        allowedWorldMaskRequested = (
            bool(obstacle.get("allowedBaseContactObjects"))
            and bool(obstacle.get("allowedBaseContactBodies"))
        )
        allowedPairMaskRequested = bool(
            obstacle.get("allowedEnvironmentContactPairs")
        )
        registeredPairBackend = all(name in obstacle for name in (
            "geometryModel", "geometryData", "pairMetadata"))

        # 分开保存两个含义：
        #   computeMinimumDistancesRequested：用户是否明确要求逐状态输出最小距离；
        #   computeDistances：当前严格后端是否因安全距离或允许接触白名单而
        #   必须计算完整距离矩阵。
        #
        # 固定基座快路径只能由前者决定是否禁用。若直接使用computeDistances，
        # allowedBaseContactObjects非空会让它恒为true，从而错误关闭快路径。
        computeMinimumDistancesRequested = bool(
            obstacle.get("computeMinimumDistances", False)
        )
        minimumDistance = float(obstacle.get("minimumDistance", 0.0))
        # The registered backend knows each pair's body/object names before
        # invoking hpp-fcl.  With no distance audit requested it can compile
        # MATLAB's base-mount and explicit environment whitelists into one
        # exact pair filter.  This restores collision-only early exit for all
        # non-whitelisted pairs.
        prefilterAllowedContacts = (
            (allowedWorldMaskRequested or allowedPairMaskRequested)
            and registeredPairBackend
            and not computeMinimumDistancesRequested
            and minimumDistance <= 0.0
        )
        allowedBasePairs = set()
        allowedEnvironmentPairs = set()
        if prefilterAllowedContacts:
            allowedBasePairs = resolve_allowed_base_contact_pairs(
                obstacle.get("allowedBaseContactBodies", []),
                obstacle.get("allowedBaseContactObjects", []),
            )
            allowedEnvironmentPairs = resolve_allowed_environment_pairs(
                obstacle.get("allowedEnvironmentContactPairs", []),
                _robot_object_names(robot),
                resolveEnvironmentNames(obstacle),
            )
        allowedContactPairs = allowedBasePairs | allowedEnvironmentPairs

        computeDistances = (
            computeMinimumDistancesRequested
            or minimumDistance > 0.0
            or ((allowedWorldMaskRequested or allowedPairMaskRequested)
                and not prefilterAllowedContacts)
        )

        fast_cfg = obstacle.get("fastFixedBaseContact", None)
        fastFixedBaseMode = (
            isinstance(fast_cfg, dict)
            and bool(fast_cfg.get("enabled", False))
        )

        # prepare_collision_fast_mode已在参考构型上用完整距离矩阵验证白名单，
        # 并在环境检查副本中清除了全部固定安装底座。因而存在多个允许接触
        # 底座时也可以使用严格等价的双通道快路径；距离审计仍走完整后端。
        if (
            fastFixedBaseMode
            and not computeMinimumDistancesRequested
            and minimumDistance <= 0.0
            and not allowedPairMaskRequested
        ):
            exactCombinedMode = bool(fast_cfg.get("exactCombinedMode", False))
            staticDualPassExact = bool(
                fast_cfg.get("staticDualPassExact", False)
            )

            if exactCombinedMode:
                result["fastModeUsed"] = True
                searchOnlyCombined = bool(
                    fast_cfg.get("combinedSearchMode", False)
                )
                result["fastModeExact"] = not searchOnlyCombined
                environmentRobot = fast_cfg["environmentRobot"]
                collisionEnvironment = obstacle["env"]
                if "environment" in fast_cfg:
                    collisionEnvironment = fast_cfg["environment"]

                expected_count = int(
                    fast_cfg.get("environmentObjectCount", len(collisionEnvironment))
                )
                if len(collisionEnvironment) != expected_count:
                    raise RuntimeError(
                        "collision_backend_check:FastEnvironmentChanged: "
                        "快速碰撞模式准备后环境对象数量发生变化，"
                        "请重新调用prepare_collision_fast_mode"
                    )

                combined = _check_combined_collision(
                    environmentRobot,
                    qCollision,
                    collisionEnvironment,
                    check_self=checkSelf,
                    skipped_self_pairs=skippedSelfCollisions,
                    stop_at_first=True,
                )
                result["selfCollision"] = combined["selfCollision"]
                result["environmentCollision"] = combined["environmentCollision"]
                result["rawStatus"] = combined["rawStatus"]

                if result["selfCollision"]:
                    result["minimumSelfDistance"] = 0.0
                if result["environmentCollision"]:
                    result["minimumEnvironmentDistance"] = 0.0

                result["success"] = True
                return result

            result["fastModeUsed"] = True
            result["fastModeExact"] = staticDualPassExact

            # v17先查环境；若已碰撞，状态必然无效，可安全短路。
            result["fastPassOrder"] = "environment_then_self"
            environment_status = []
            self_status = []

            if checkEnvironment:
                environmentRobot = fast_cfg["environmentRobot"]
                expected_count = int(
                    fast_cfg.get(
                        "originalEnvironmentObjectCount", len(obstacle["env"])
                    )
                )
                if len(obstacle["env"]) != expected_count:
                    raise RuntimeError(
                        "collision_backend_check:FastEnvironmentChanged: "
                        "快速碰撞模式准备后环境对象数量发生变化，"
                        "请重新调用prepare_collision_fast_mode"
                    )

                environment_result = _check_environment_collision(
                    environmentRobot,
                    qCollision,
                    obstacle["env"],
                    stop_at_first=True,
                    compute_distance=False,
                )
                environment_status = environment_result["rawStatus"]
                result["environmentCollision"] = environment_result["collision"]

                if result["environmentCollision"]:
                    result["minimumEnvironmentDistance"] = 0.0
                    result["rawStatus"] = list(environment_status)
                    result["classificationShortCircuited"] = checkSelf
                    result["success"] = True
                    return result

            if checkSelf:
                self_result = _check_self_collision(
                    robot,
                    qCollision,
                    skippedSelfCollisions,
                    stop_at_first=True,
                    compute_distance=False,
                )
                self_status = self_result["rawStatus"]
                result["selfCollision"] = self_result["collision"]

            result["rawStatus"] = list(self_status) + list(environment_status)
            if result["selfCollision"]:
                result["minimumSelfDistance"] = 0.0
            if result["environmentCollision"]:
                result["minimumEnvironmentDistance"] = 0.0

            result["success"] = True
            return result

        # =====================================================
        # 普通严格碰撞后端
        # =====================================================
        if checkEnvironment:
            # obstacle_create has already reproduced MATLAB checkCollision's
            # single robot+environment pair registry.  Use that Pinocchio
            # GeometryModel directly so GeometryData, pair ids and environment
            # classification stay consistent on Melodic's old bindings.
            if registeredPairBackend:
                combined = _check_registered_collision_pairs(
                    robot,
                    qCollision,
                    obstacle,
                    check_self=checkSelf,
                    skipped_self_pairs=skippedSelfCollisions,
                    stop_at_first=not computeDistances,
                    compute_distance=computeDistances,
                    allowed_environment_pairs=allowedContactPairs,
                )
            else:
                combined = _check_combined_collision(
                    robot,
                    qCollision,
                    obstacle["env"],
                    check_self=checkSelf,
                    skipped_self_pairs=skippedSelfCollisions,
                    stop_at_first=not computeDistances,
                    compute_distance=computeDistances,
                )
            result["rawStatus"] = combined["rawStatus"]

            if computeDistances:
                result["minimumSelfDistance"] = combined["minimumSelfDistance"]
                result["minimumEnvironmentDistance"] = combined[
                    "minimumEnvironmentDistance"
                ]
                result["distanceComputed"] = True
                result["selfCollision"] = checkSelf and combined["selfCollision"]

                environment_collision_mask = np.asarray(
                    combined["environmentCollisionMask"], dtype=bool
                )
                environment_collision_mask, removedAllowedPairs = (
                    removeAllowedBaseContacts(
                        environment_collision_mask, robot, obstacle
                    )
                )
                environment_collision_mask, removedEnvironmentPairs = (
                    removeAllowedEnvironmentContacts(
                        environment_collision_mask, robot, obstacle
                    )
                )

                result["allowedBaseContactPairsRemoved"] = removedAllowedPairs
                result["allowedEnvironmentContactPairsRemoved"] = (
                    removedEnvironmentPairs
                )
                result["environmentCollisionMask"] = environment_collision_mask
                result["environmentCollision"] = bool(
                    np.any(environment_collision_mask)
                )

                robot_names = _robot_object_names(robot)
                environment_names = resolveEnvironmentNames(obstacle)
                colliding_pairs = []
                for robot_idx, env_idx in np.argwhere(environment_collision_mask):
                    if (
                        robot_idx < len(robot_names)
                        and env_idx < len(environment_names)
                    ):
                        colliding_pairs.append(
                            [robot_names[robot_idx], environment_names[env_idx]]
                        )
                result["collidingEnvironmentPairs"] = colliding_pairs
            else:
                result["selfCollision"] = checkSelf and combined["selfCollision"]
                result["environmentCollision"] = combined[
                    "environmentCollision"
                ]
                # Collision-only mode still has a mask for the first hit.
                # Preserve its names instead of reporting a misleading empty list.
                mask = np.asarray(combined["environmentCollisionMask"], dtype=bool)
                result["environmentCollisionMask"] = mask
                robot_names = _robot_object_names(robot)
                environment_names = resolveEnvironmentNames(obstacle)
                result["collidingEnvironmentPairs"] = [
                    [robot_names[i], environment_names[j]]
                    for i, j in np.argwhere(mask)
                    if i < len(robot_names) and j < len(environment_names)]
                if prefilterAllowedContacts:
                    result["allowedBaseContactPairsRemoved"] = [
                        list(pair) for pair in sorted(allowedBasePairs)
                    ]
                    result["allowedEnvironmentContactPairsRemoved"] = [
                        list(pair) for pair in sorted(allowedEnvironmentPairs)
                    ]

        elif checkSelf:
            self_result = _check_self_collision(
                robot,
                qCollision,
                skippedSelfCollisions,
                stop_at_first=not computeDistances,
                compute_distance=computeDistances,
            )
            result["rawStatus"] = self_result["rawStatus"]
            if computeDistances:
                result["minimumSelfDistance"] = self_result["minimumDistance"]
                result["distanceComputed"] = True
            result["selfCollision"] = self_result["collision"]

        if result["selfCollision"]:
            result["minimumSelfDistance"] = 0.0
        if result["environmentCollision"]:
            result["minimumEnvironmentDistance"] = 0.0

        if minimumDistance > 0.0:
            result["safetyDistanceViolation"] = (
                result["minimumSelfDistance"] < minimumDistance
                or result["minimumEnvironmentDistance"] < minimumDistance
            )

        result["success"] = True
        return result

    except Exception as exc:
        result["exceptionMessage"] = str(exc)
        result["exceptionIdentifier"] = exc.__class__.__name__
        return result


def expandPlanningConfiguration(qPlanning, obstacle):
    # EXPANDPLANNINGCONFIGURATION 将双臂规划状态嵌入完整URDF构型。
    #
    # 原碰撞分类、安装接触白名单和快速双通道逻辑保持不变；这里只在
    # 进入机器人模型前补回未参与规划的活动关节。

    qPlanning = np.asarray(qPlanning, dtype=float).reshape(-1)
    planningIndices = obstacle.get("planningToRobotIndices", None)
    robotReferenceConfiguration = obstacle.get(
        "robotReferenceConfiguration", None
    )
    adapter = str(obstacle.get("configurationAdapter", ""))

    if planningIndices is None or robotReferenceConfiguration is None:
        if adapter != "rm75_14_to_full":
            return qPlanning.copy()

    if planningIndices is None:
        return qPlanning.copy()

    planningIndices = np.asarray(planningIndices, dtype=int).reshape(-1)
    if qPlanning.size != planningIndices.size:
        raise ValueError(
            "collision_backend_check:ConfigurationDimension: "
            "双臂碰撞构型必须为%d维，当前为%d维。"
            % (planningIndices.size, qPlanning.size)
        )

    qRobot = np.asarray(
        robotReferenceConfiguration, dtype=float
    ).reshape(-1).copy()
    qRobot[planningIndices] = qPlanning
    return qRobot


def resolveSkippedSelfCollisions(robot, obstacle):
    # 优先使用父子连杆跳过语义。只有用户确实配置了额外允许
    # 碰撞对时，才构造完整pair集合。

    skipParents = bool(obstacle.get("skipParentCollision", False))
    extraPairs = obstacle.get("allowedPairs", [])
    skipPairs = []

    if skipParents:
        skipPairs.extend(_parent_child_body_pairs(robot))

    if extraPairs is not None:
        for pair in extraPairs:
            if len(pair) != 2:
                raise ValueError(
                    "collision_backend_check:InvalidAllowedPairs: "
                    "obstacle.allowedPairs必须是N×2名称数组。"
                )
            skipPairs.append((str(pair[0]), str(pair[1])))

    validNames = set(_robot_object_names(robot))
    unknownNames = sorted(
        set(
            name
            for pair in skipPairs
            for name in pair
            if name not in validNames
        )
    )
    if unknownNames:
        raise ValueError(
            "collision_backend_check:UnknownSkippedBody: "
            "SkippedSelfCollisions包含未知刚体：%s"
            % ", ".join(unknownNames)
        )

    canonical_seen = set()
    unique_pairs = []
    for pair in skipPairs:
        canonical = tuple(sorted(pair))
        if canonical in canonical_seen:
            continue
        canonical_seen.add(canonical)
        unique_pairs.append(pair)
    return unique_pairs


def removeAllowedBaseContacts(collisionMask, robot, obstacle):
    # REMOVEALLOWEDBASECONTACTS 从环境碰撞mask中移除合法安装接触。
    removedPairs = []
    collisionMask = np.asarray(collisionMask, dtype=bool).copy()

    if collisionMask.size == 0:
        return collisionMask, removedPairs

    allowedBodyNames = obstacle.get("allowedBaseContactBodies", [])
    allowedObjectNames = obstacle.get("allowedBaseContactObjects", [])
    if not allowedBodyNames or not allowedObjectNames:
        return collisionMask, removedPairs

    robotObjectNames = _robot_object_names(robot)
    environmentNames = resolveEnvironmentNames(obstacle)
    allowedBodyNames = [
        str(name) for name in allowedBodyNames if str(name) in robotObjectNames
    ]
    allowedObjectNames = [
        str(name)
        for name in allowedObjectNames
        if str(name) in environmentNames
    ]

    for bodyName in allowedBodyNames:
        bodyIndex = robotObjectNames.index(bodyName)
        for objectName in allowedObjectNames:
            environmentIndex = environmentNames.index(objectName)
            if (
                bodyIndex < collisionMask.shape[0]
                and environmentIndex < collisionMask.shape[1]
                and collisionMask[bodyIndex, environmentIndex]
            ):
                collisionMask[bodyIndex, environmentIndex] = False
                removedPairs.append([bodyName, objectName])

    return collisionMask, removedPairs


def removeAllowedEnvironmentContacts(collisionMask, robot, obstacle):
    # REMOVEALLOWEDENVIRONMENTCONTACTS Remove only explicitly listed pairs.
    removedPairs = []
    collisionMask = np.asarray(collisionMask, dtype=bool).copy()
    pairs = obstacle.get("allowedEnvironmentContactPairs", [])

    if collisionMask.size == 0 or pairs is None or len(pairs) == 0:
        return collisionMask, removedPairs

    robotObjectNames = _robot_object_names(robot)
    environmentNames = resolveEnvironmentNames(obstacle)

    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(
                "collision_backend_check:InvalidAllowedEnvironmentPairs: "
                "allowedEnvironmentContactPairs必须是N×2字符串数组。"
            )

        bodyName = str(pair[0])
        environmentName = str(pair[1])
        if bodyName not in robotObjectNames or environmentName not in environmentNames:
            raise ValueError(
                "collision_backend_check:UnknownAllowedEnvironmentPair: "
                "允许接触对不存在：%s <-> %s。"
                % (bodyName, environmentName)
            )

        bodyIndex = robotObjectNames.index(bodyName)
        environmentIndex = environmentNames.index(environmentName)
        if (
            bodyIndex < collisionMask.shape[0]
            and environmentIndex < collisionMask.shape[1]
            and collisionMask[bodyIndex, environmentIndex]
        ):
            collisionMask[bodyIndex, environmentIndex] = False
            removedPairs.append([bodyName, environmentName])

    return collisionMask, removedPairs


def resolveEnvironmentNames(obstacle):
    names = []
    fixed = obstacle.get("fixed", {})
    dynamic = obstacle.get("dynamic", {})

    for metadata in fixed.get("metadata", []):
        if isinstance(metadata, dict):
            names.append(str(metadata.get("name", "")))
        else:
            names.append(str(getattr(metadata, "name", "")))

    for metadata in dynamic.get("metadata", []):
        if isinstance(metadata, dict):
            names.append(str(metadata.get("name", "")))
        else:
            names.append(str(getattr(metadata, "name", "")))

    if len(names) != len(obstacle.get("env", [])):
        names = [
            "environment_%d" % (index + 1)
            for index in range(len(obstacle.get("env", [])))
        ]
    return names


def normalizeAllowedBaseContacts(robot, obstacle):
    # NORMALIZEALLOWEDBASECONTACTS 规范化安装接触白名单。
    obstacle = dict(obstacle)
    robotObjectNames = _robot_object_names(robot)

    if obstacle.get("allowedBaseContactBodies"):
        allowedBodies = [
            str(name) for name in obstacle["allowedBaseContactBodies"]
        ]
    elif obstacle.get("allowedBaseContactBodyName"):
        value = obstacle["allowedBaseContactBodyName"]
        if isinstance(value, (list, tuple, np.ndarray)):
            allowedBodies = [str(name) for name in value]
        else:
            allowedBodies = [str(value)]
        allowedBodies.extend(
            [
                "l_elfin_base_link",
                "l_elfin_base",
                "r_elfin_base_link",
                "r_elfin_base",
            ]
        )
    else:
        allowedBodies = [
            "l_elfin_base_link",
            "l_elfin_base",
            "r_elfin_base_link",
            "r_elfin_base",
            "elfin_base_link",
            "elfin_base",
            "base_link",
        ]

    allowedBodies = _stable_unique(allowedBodies)
    allowedBodies = [
        name for name in allowedBodies if name in robotObjectNames
    ]
    obstacle["allowedBaseContactBodies"] = allowedBodies

    allowedObjects = [
        str(name) for name in obstacle.get("allowedBaseContactObjects", [])
    ]
    environmentNames = resolveEnvironmentNames(obstacle)
    allowedObjects = [
        name for name in allowedObjects if name in environmentNames
    ]
    obstacle["allowedBaseContactObjects"] = allowedObjects
    return obstacle


def minimumFinitePositive(matrix):
    matrix = np.asarray(matrix, dtype=float)
    values = matrix[np.isfinite(matrix) & (matrix >= 0.0)]
    if values.size == 0:
        return float("inf")
    return float(np.min(values))


# =============================================================
# Pinocchio / hpp-fcl backend helpers
# =============================================================

def _check_self_collision(
    robot, q, skipped_self_pairs, stop_at_first=False, compute_distance=False
):
    if hppfcl is None:
        raise ImportError("hppfcl Python module is required.")

    _update_robot_geometry(robot, q)
    collision_model = robot.collision_model
    collision_data = robot.collision_data
    skipped = set(tuple(sorted(pair)) for pair in skipped_self_pairs)
    raw_status = []
    collision = False
    minimum_distance = float("inf")

    for pair in collision_model.collisionPairs:
        body1 = _geometry_parent_frame_name(robot, pair.first)
        body2 = _geometry_parent_frame_name(robot, pair.second)

        if tuple(sorted((body1, body2))) in skipped:
            continue

        if compute_distance:
            dreq = hppfcl.DistanceRequest()
            dres = hppfcl.DistanceResult()
            d = hppfcl.distance(
                collision_model.geometryObjects[pair.first].geometry,
                collision_data.oMg[pair.first],
                collision_model.geometryObjects[pair.second].geometry,
                collision_data.oMg[pair.second],
                dreq,
                dres,
            )
            minimum_distance = min(minimum_distance, float(d))

        creq = hppfcl.CollisionRequest()
        cres = hppfcl.CollisionResult()
        contacts = hppfcl.collide(
            collision_model.geometryObjects[pair.first].geometry,
            collision_data.oMg[pair.first],
            collision_model.geometryObjects[pair.second].geometry,
            collision_data.oMg[pair.second],
            creq,
            cres,
        )
        collided = contacts > 0
        raw_status.append(bool(collided))
        if collided:
            collision = True
            minimum_distance = 0.0
            if stop_at_first:
                break

    return {
        "collision": collision,
        "minimumDistance": minimum_distance,
        "rawStatus": raw_status,
    }


def _check_environment_collision(
    robot, q, environment, stop_at_first=False, compute_distance=False
):
    result = _check_combined_collision(
        robot,
        q,
        environment,
        check_self=False,
        skipped_self_pairs=[],
        stop_at_first=stop_at_first,
        compute_distance=compute_distance,
    )
    return {
        "collision": result["environmentCollision"],
        "minimumDistance": result["minimumEnvironmentDistance"],
        "rawStatus": result["environmentRawStatus"],
    }


def _check_registered_collision_pairs(
    robot,
    q,
    obstacle,
    check_self,
    skipped_self_pairs,
    stop_at_first=False,
    compute_distance=False,
    allowed_environment_pairs=None,
):
    """Evaluate obstacle_create's MATLAB-equivalent combined pair registry."""
    geometry_model = obstacle["geometryModel"]
    geometry_data = obstacle["geometryData"]
    pair_metadata = obstacle["pairMetadata"]

    if len(pair_metadata) != len(geometry_model.collisionPairs):
        raise RuntimeError(
            "pairMetadata count does not match GeometryModel collisionPairs.")

    allowed_environment_pairs = set(allowed_environment_pairs or [])
    if allowed_environment_pairs and stop_at_first and not compute_distance:
        return _check_registered_collision_pairs_fast(
            robot,
            q,
            obstacle,
            check_self,
            skipped_self_pairs,
            allowed_environment_pairs,
        )

    update_geometry_placements(
        robot.model,
        robot.data,
        geometry_model,
        geometry_data,
        q,
    )

    robot_names = _robot_object_names(robot)
    environment_names = resolveEnvironmentNames(obstacle)
    environment_mask = np.zeros(
        (len(robot_names), len(environment_names)), dtype=bool)
    skipped = set(tuple(sorted(pair)) for pair in skipped_self_pairs)

    self_collision = False
    environment_collision = False
    minimum_self_distance = float("inf")
    minimum_environment_distance = float("inf")
    self_raw_status = []
    environment_raw_status = []

    for pair_id, metadata in enumerate(pair_metadata):
        kind = str(metadata.kind)
        if metadata_is_allowed_environment_pair(
                metadata, allowed_environment_pairs):
            continue
        if kind == "self":
            if not check_self:
                continue
            body_a = str(metadata.firstBodyName)
            body_b = str(metadata.secondBodyName)
            if tuple(sorted((body_a, body_b))) in skipped:
                continue
        elif kind != "environment":
            continue

        distance = None
        if compute_distance:
            distance = compute_pair_distance(
                geometry_model, geometry_data, pair_id)

        collided = compute_pair_collision(
            geometry_model, geometry_data, pair_id)

        if kind == "self":
            self_raw_status.append(bool(collided))
            if distance is not None:
                minimum_self_distance = min(
                    minimum_self_distance, float(distance))
            if collided:
                self_collision = True
                minimum_self_distance = 0.0
        else:
            environment_raw_status.append(bool(collided))
            if distance is not None:
                minimum_environment_distance = min(
                    minimum_environment_distance, float(distance))
            if collided:
                environment_collision = True
                minimum_environment_distance = 0.0
                body_name = str(metadata.robotBodyName)
                environment_name = str(metadata.environmentName)
                if (body_name in robot_names and
                        environment_name in environment_names):
                    environment_mask[
                        robot_names.index(body_name),
                        environment_names.index(environment_name),
                    ] = True

        if collided and stop_at_first:
            break

    return {
        "selfCollision": self_collision,
        "environmentCollision": environment_collision,
        "minimumSelfDistance": minimum_self_distance,
        "minimumEnvironmentDistance": minimum_environment_distance,
        "environmentCollisionMask": environment_mask,
        "rawStatus": list(self_raw_status) + list(environment_raw_status),
        "environmentRawStatus": environment_raw_status,
    }


def _check_registered_collision_pairs_fast(
    robot,
    q,
    obstacle,
    check_self,
    skipped_self_pairs,
    allowed_environment_pairs,
):
    """Run the filtered registry in Pinocchio's C++ collision loop.

    A private GeometryData is attached to the shallow stage-2 obstacle overlay,
    so deactivating MATLAB-whitelisted pairs never changes the base planner's
    collision context.
    """
    geometry_model = obstacle["geometryModel"]
    pair_metadata = obstacle["pairMetadata"]
    skipped = set(tuple(sorted(pair)) for pair in skipped_self_pairs)
    signature = (
        bool(check_self),
        tuple(sorted(skipped)),
        tuple(sorted(allowed_environment_pairs)),
    )

    geometry_data = obstacle.get("_filteredGeometryData")
    if (geometry_data is None or
            obstacle.get("_filteredGeometryDataSignature") != signature):
        geometry_data = pin.GeometryData(geometry_model)
        for pair_id, metadata in enumerate(pair_metadata):
            deactivate = metadata_is_allowed_environment_pair(
                metadata, allowed_environment_pairs)
            if str(metadata.kind) == "self":
                body_a = str(metadata.firstBodyName)
                body_b = str(metadata.secondBodyName)
                deactivate = (
                    deactivate
                    or not check_self
                    or tuple(sorted((body_a, body_b))) in skipped
                )
            if deactivate:
                geometry_data.deactivateCollisionPair(int(pair_id))
        obstacle["_filteredGeometryData"] = geometry_data
        obstacle["_filteredGeometryDataSignature"] = signature

    update_geometry_placements(
        robot.model,
        robot.data,
        geometry_model,
        geometry_data,
        q,
    )
    collided = bool(pin.computeCollisions(
        geometry_model, geometry_data, True))

    robot_names = _robot_object_names(robot)
    environment_names = resolveEnvironmentNames(obstacle)
    environment_mask = np.zeros(
        (len(robot_names), len(environment_names)), dtype=bool)
    if not collided:
        return {
            "selfCollision": False,
            "environmentCollision": False,
            "minimumSelfDistance": float("inf"),
            "minimumEnvironmentDistance": float("inf"),
            "environmentCollisionMask": environment_mask,
            "rawStatus": [],
            "environmentRawStatus": [],
        }

    # computeCollisions traverses pair ids in order and stops on the first
    # collision.  Scanning from the start therefore cannot select a stale
    # result belonging to a later, unevaluated pair from a previous state.
    collision_pair_id = None
    for pair_id in range(len(pair_metadata)):
        if not bool(geometry_data.activeCollisionPairs[pair_id]):
            continue
        if collision_result_is_collision(
                geometry_data.collisionResults[pair_id]):
            collision_pair_id = pair_id
            break
    if collision_pair_id is None:
        raise RuntimeError(
            "Pinocchio reported collision without a colliding active pair.")

    metadata = pair_metadata[collision_pair_id]
    self_collision = str(metadata.kind) == "self"
    environment_collision = str(metadata.kind) == "environment"
    if environment_collision:
        body_name = str(metadata.robotBodyName)
        environment_name = str(metadata.environmentName)
        if body_name in robot_names and environment_name in environment_names:
            environment_mask[
                robot_names.index(body_name),
                environment_names.index(environment_name),
            ] = True

    return {
        "selfCollision": self_collision,
        "environmentCollision": environment_collision,
        "minimumSelfDistance": 0.0 if self_collision else float("inf"),
        "minimumEnvironmentDistance": (
            0.0 if environment_collision else float("inf")),
        "environmentCollisionMask": environment_mask,
        "rawStatus": [True],
        "environmentRawStatus": [True] if environment_collision else [],
    }


def _check_combined_collision(
    robot,
    q,
    environment,
    check_self,
    skipped_self_pairs,
    stop_at_first=False,
    compute_distance=False,
):
    if hppfcl is None:
        raise ImportError(
            "hppfcl Python module is required for collision_backend_check()."
        )

    _update_robot_geometry(robot, q)
    robot_names = _robot_object_names(robot)
    environment_mask = np.zeros(
        (len(robot_names), len(environment)), dtype=bool
    )

    self_collision = False
    environment_collision = False
    minimum_self_distance = float("inf")
    minimum_environment_distance = float("inf")
    self_raw_status = []

    if check_self:
        self_result = _check_self_collision(
            robot,
            q,
            skipped_self_pairs,
            stop_at_first=stop_at_first,
            compute_distance=compute_distance,
        )
        self_collision = self_result["collision"]
        minimum_self_distance = self_result["minimumDistance"]
        self_raw_status = self_result["rawStatus"]
        if self_collision and stop_at_first:
            return {
                "selfCollision": True,
                "environmentCollision": False,
                "minimumSelfDistance": 0.0,
                "minimumEnvironmentDistance": float("inf"),
                "environmentCollisionMask": environment_mask,
                "rawStatus": list(self_raw_status),
                "environmentRawStatus": [],
            }

    environment_raw_status = []
    collision_model = robot.collision_model
    collision_data = robot.collision_data

    for geometry_index, geometry_object in enumerate(
        collision_model.geometryObjects
    ):
        robot_body_name = _geometry_parent_frame_name(robot, geometry_index)
        if robot_body_name not in robot_names:
            continue
        robot_index = robot_names.index(robot_body_name)
        robot_tf = collision_data.oMg[geometry_index]

        for environment_index, environment_object in enumerate(environment):
            env_geometry, env_tf = _resolve_environment_geometry(
                environment_object
            )

            if compute_distance:
                dreq = hppfcl.DistanceRequest()
                dres = hppfcl.DistanceResult()
                d = hppfcl.distance(
                    geometry_object.geometry,
                    robot_tf,
                    env_geometry,
                    env_tf,
                    dreq,
                    dres,
                )
                minimum_environment_distance = min(
                    minimum_environment_distance, float(d)
                )

            creq = hppfcl.CollisionRequest()
            cres = hppfcl.CollisionResult()
            contacts = hppfcl.collide(
                geometry_object.geometry,
                robot_tf,
                env_geometry,
                env_tf,
                creq,
                cres,
            )
            collided = contacts > 0
            environment_raw_status.append(bool(collided))

            if collided:
                environment_collision = True
                minimum_environment_distance = 0.0
                environment_mask[robot_index, environment_index] = True
                if stop_at_first:
                    return {
                        "selfCollision": self_collision,
                        "environmentCollision": True,
                        "minimumSelfDistance": minimum_self_distance,
                        "minimumEnvironmentDistance": 0.0,
                        "environmentCollisionMask": environment_mask,
                        "rawStatus": list(self_raw_status)
                        + list(environment_raw_status),
                        "environmentRawStatus": environment_raw_status,
                    }

    return {
        "selfCollision": self_collision,
        "environmentCollision": environment_collision,
        "minimumSelfDistance": minimum_self_distance,
        "minimumEnvironmentDistance": minimum_environment_distance,
        "environmentCollisionMask": environment_mask,
        "rawStatus": list(self_raw_status) + list(environment_raw_status),
        "environmentRawStatus": environment_raw_status,
    }


def _update_robot_geometry(robot, q):
    q = np.asarray(q, dtype=float).reshape(-1)
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    pin.updateGeometryPlacements(
        robot.model,
        robot.data,
        robot.collision_model,
        robot.collision_data,
        q,
    )


def _resolve_environment_geometry(environment_object):
    if isinstance(environment_object, dict):
        geometry = environment_object["geometry"]
        placement = environment_object.get("placement", pin.SE3.Identity())
    else:
        geometry = getattr(environment_object, "geometry")
        placement = getattr(environment_object, "placement", pin.SE3.Identity())
    return geometry, placement


def _geometry_parent_frame_name(robot, geometry_index):
    geometry_object = robot.collision_model.geometryObjects[geometry_index]
    return geometry_owner_name(robot.model, geometry_object)


def _robot_object_names(robot):
    names = []
    for frame in robot.model.frames:
        if frame.type == pin.FrameType.BODY:
            if frame.name == "world":
                continue
            if frame.name not in names:
                names.append(str(frame.name))
    if "world" not in names:
        names.append("world")
    return names


def _parent_child_body_pairs(robot):
    pairs = []
    body_frames = [
        frame for frame in robot.model.frames if frame.type == pin.FrameType.BODY
    ]

    for frame in body_frames:
        if frame.name == "world":
            continue

        parent_name = "world"
        frame_joint_id = frame_parent_joint(frame)
        parent_joint_id = int(robot.model.parents[frame_joint_id])
        if parent_joint_id != 0:
            candidates = [
                f.name
                for f in body_frames
                if frame_parent_joint(f) == parent_joint_id
                and f.name != frame.name
            ]
            if candidates:
                parent_name = str(candidates[-1])

        pairs.append((str(parent_name), str(frame.name)))
    return pairs


def _stable_unique(values):
    result = []
    seen = set()
    for value in values:
        value = str(value)
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


if __name__ == "__main__":
    print("collision_backend_check.py loaded successfully.")
