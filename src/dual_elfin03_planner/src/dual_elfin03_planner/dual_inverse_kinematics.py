#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""双 Elfin03 逆运动学，逐项对应 rm75_ik.m::solveDualArmTargets。"""
from __future__ import absolute_import, division, print_function

import time
import numpy as np

from .config_node import ConfigNode
from .elfin03_fk import dual_elfin03_fk
from .elfin03_ik import (
    apply_defaults, candidate_score, classify_failure, create_seeds,
    empty_attempt, evaluate_state_validity, pinocchio_iterative_ik,
    select_distinct_goal_candidates,
)
from .kinematics_utils import (
    as_vector, rotation_angle_error, validate_homogeneous_transform,
)


def _resolve_dual_target_transforms(target_world):
    """对应 MATLAB resolveDualTargetTransforms。"""
    if isinstance(target_world, dict):
        if "left" not in target_world or "right" not in target_world:
            raise ValueError("Dual target mapping must contain left and right.")
        left, right = target_world["left"], target_world["right"]
    elif isinstance(target_world, (list, tuple)) and len(target_world) == 2:
        left, right = target_world
    else:
        array = np.asarray(target_world, dtype=float)
        if array.shape != (4, 4, 2):
            raise ValueError(
                "Dual target must be a (4,4,2) array, [TLeft, TRight], "
                "or {'left': TLeft, 'right': TRight}."
            )
        left, right = array[:, :, 0], array[:, :, 1]
    return (
        validate_homogeneous_transform(left, "left target"),
        validate_homogeneous_transform(right, "right target"),
    )


def _dual_target_stack(left, right):
    """MATLAB cat(3,TLeft,TRight) 的 NumPy 等价形式。"""
    return np.stack((left, right), axis=2)


def dual_elfin03_ik(cfg, target_world, options=None):
    """
    求解双 TCP 目标，保持 MATLAB solveDualArmTargets 的外层算法顺序。

    同一 seed 先求左 TCP，再用左侧求解后的完整配置求右 TCP；之后
    对完整 12 维候选统一执行 FK、限位、状态有效性、评分和去重。
    仅将 MATLAB LM 求解步骤替换为 Pinocchio Jacobian/log6 阻尼最小二乘。
    """
    if not hasattr(cfg, "robot") or cfg.robot is None:
        raise ValueError("cfg.robot must be loaded for dual IK.")

    left_goal, right_goal = _resolve_dual_target_transforms(target_world)
    options = apply_defaults(cfg, options)
    seeds = create_seeds(cfg, options)
    start_time = time.time()
    absolute_deadline = start_time + float(options.maxSolveTime)
    attempts = []
    distinct_candidates = []

    for seed_index, seed in enumerate(seeds):
        if (time.time() >= absolute_deadline or
                len(distinct_candidates) >= int(options.maxGoalCandidates)):
            break

        attempt = empty_attempt()
        attempt.attemptIndex = len(attempts) + 1
        attempt.source = "numerical_dual_pose"
        attempt.seedIndex = seed_index + 1
        attempt.targetVariantIndex = 1
        attempt.TWorldTCPGoal = _dual_target_stack(left_goal, right_goal)
        attempt.initialGuess = np.asarray(seed, dtype=float).reshape(-1).copy()

        # MATLAB: leftIK(...,qRobotSeed)，随后 rightIK(...,qRobotLeft)。
        try:
            left_options = options.copy()
            left_options.eeName = str(cfg.leftEEName)
            q_left, left_info = pinocchio_iterative_ik(
                cfg, left_goal, attempt.initialGuess, options.weights,
                left_options, absolute_deadline, position_only=False,
            )
            right_options = options.copy()
            right_options.eeName = str(cfg.rightEEName)
            q_candidate, right_info = pinocchio_iterative_ik(
                cfg, right_goal, q_left, options.weights,
                right_options, absolute_deadline, position_only=False,
            )
            attempt.solutionInfo = ConfigNode.from_mapping({
                "left": left_info, "right": right_info,
            })
        except Exception as exception:
            attempt.reason = "ik_solver_exception"
            attempt.exceptionMessage = str(exception)
            attempts.append(attempt)
            continue

        q_candidate = as_vector(q_candidate, "qCandidate", int(cfg.nq))
        attempt.q = q_candidate.copy()
        fk_candidate = dual_elfin03_fk(cfg, q_candidate)
        left_position_error = float(np.linalg.norm(
            fk_candidate.TWorldLeftTCP[0:3, 3] - left_goal[0:3, 3]))
        right_position_error = float(np.linalg.norm(
            fk_candidate.TWorldRightTCP[0:3, 3] - right_goal[0:3, 3]))
        left_orientation_error = rotation_angle_error(
            left_goal[0:3, 0:3], fk_candidate.TWorldLeftTCP[0:3, 0:3])
        right_orientation_error = rotation_angle_error(
            right_goal[0:3, 0:3], fk_candidate.TWorldRightTCP[0:3, 0:3])

        attempt.positionError = max(left_position_error, right_position_error)
        attempt.orientationError = max(
            left_orientation_error, right_orientation_error)
        attempt.orientationDeviation = 0.0
        attempt.poseValid = bool(
            attempt.positionError <= float(options.positionTolerance) and
            attempt.orientationError <= float(options.orientationTolerance))
        attempt.limitValid = bool(
            np.all(q_candidate >= np.asarray(cfg.qPlanMin, dtype=float) -
                   float(options.jointTolerance)) and
            np.all(q_candidate <= np.asarray(cfg.qPlanMax, dtype=float) +
                   float(options.jointTolerance)))

        if not attempt.poseValid:
            attempt.reason = "pose_tolerance_not_satisfied"
            attempts.append(attempt)
            continue
        if not attempt.limitValid:
            attempt.reason = "planning_joint_limit_violation"
            attempts.append(attempt)
            continue

        state_valid, state_detail = evaluate_state_validity(q_candidate, options)
        attempt.stateValid = bool(state_valid)
        attempt.stateDetail = state_detail
        if not state_valid:
            attempt.reason = "invalid_state:{}".format(str(state_detail.reason))
            attempts.append(attempt)
            continue

        attempt.score = candidate_score(
            q_candidate, attempt.positionError, attempt.orientationError,
            0.0, cfg, options)
        attempt.reason = "valid"
        attempts.append(attempt)

        # 对应 MATLAB appendDistinctCandidate：周期关节欧氏距离去重。
        is_new = True
        for prior in distinct_candidates:
            wrapped = np.arctan2(
                np.sin(prior - q_candidate), np.cos(prior - q_candidate))
            if float(np.linalg.norm(wrapped)) <= float(
                    options.deduplicationTolerance):
                is_new = False
                break
        if is_new:
            distinct_candidates.append(q_candidate.copy())
        if bool(options.returnFirstValid):
            break

    selected_indices, selected_scores = select_distinct_goal_candidates(
        attempts, cfg, options)
    elapsed_time = float(time.time() - start_time)
    stacked_goal = _dual_target_stack(left_goal, right_goal)

    result = ConfigNode()
    result.success = bool(selected_indices)
    result.reason = ""
    result.q = np.full(int(cfg.nq), np.nan, dtype=float)
    result.goalCandidates = np.zeros((0, int(cfg.nq)), dtype=float)
    result.goalCandidateAttemptIndices = np.asarray(
        [index + 1 for index in selected_indices], dtype=int)
    result.goalCandidateScores = np.asarray(selected_scores, dtype=float)
    result.attempts = attempts
    result.attemptedPairs = len(attempts)
    result.numericAttemptedPairs = len(attempts)
    result.uniqueCollisionFreeCount = len(selected_indices)
    result.elapsedTime = elapsed_time
    result.timedOut = elapsed_time >= float(options.maxSolveTime)
    result.TWorldLeftGoal = left_goal.copy()
    result.TWorldRightGoal = right_goal.copy()
    result.requestedTWorldTCPGoal = stacked_goal.copy()
    result.selectedTWorldTCPGoal = stacked_goal.copy()
    result.positionError = float("inf")
    result.orientationError = float("inf")
    result.stateValid = False
    result.analyticalIKAvailable = False
    result.analyticalIKUsed = False
    result.analyticalEnumerationComplete = False
    result.analyticalVariantsTried = 0
    result.analyticalCandidatesTried = 0
    result.analyticalCollisionFreeCount = 0
    result.exactCollisionCacheHits = 0

    if selected_indices:
        result.goalCandidates = np.vstack([
            np.asarray(attempts[index].q, dtype=float).reshape(1, -1)
            for index in selected_indices])
        selected_attempt = attempts[selected_indices[0]]
        q_solution = result.goalCandidates[0, :].copy()
        result.q = q_solution.copy()
        result.positionError = float(selected_attempt.positionError)
        result.orientationError = float(selected_attempt.orientationError)
        result.stateValid = bool(selected_attempt.stateValid)
        result.reason = "success"
        return q_solution, result

    q_solution = np.full(int(cfg.nq), np.nan, dtype=float)
    result.reason = classify_failure(
        attempts,
        sum(bool(attempt.poseValid) for attempt in attempts),
        sum(bool(attempt.limitValid) for attempt in attempts),
        sum(bool(attempt.stateValid) for attempt in attempts),
    )
    return q_solution, result
