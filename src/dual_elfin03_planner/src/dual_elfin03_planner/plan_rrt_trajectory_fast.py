#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
无绘图 RRT-Connect 轨迹生产接口。

对应 MATLAB：plan_rrt_trajectory_fast.m

已转换完整阶段调度、预算、严格/粗搜索 obstacle、Shortcut、平滑细化、
TOPP-RA/折线分支、控制网格对齐、最终证书复用和统一报告。各独立算法
通过显式依赖接口调用；依赖解析失败时返回失败，不生成伪轨迹。
"""
from __future__ import absolute_import, division, print_function

import copy
import time
import warnings
import numpy as np

from .config_node import ConfigNode
from .collision_utils import clone_geometry_model, require_collision_library
from .metric import path_length
from .path_validation import rrt_validate_path
from .planner_dependencies import resolve_callable
from .rrt_ShortcutPath import rrt_shortcut_path


class TrajectoryPlanningError(RuntimeError):
    def __init__(self, identifier, message):
        self.identifier = str(identifier)
        RuntimeError.__init__(self, str(message))


def _elapsed(start):
    return float(time.time() - start)


def _get(data, names, default=None):
    if isinstance(names, str):
        names = [names]
    for name in names:
        if isinstance(data, dict) and name in data:
            return data[name]
        if data is not None and hasattr(data, name):
            return getattr(data, name)
    return default


def _node(options):
    if options is None:
        return ConfigNode()
    if isinstance(options, ConfigNode):
        return options.copy()
    if isinstance(options, dict):
        return ConfigNode.from_mapping(options)
    raise TypeError("options must be dict, ConfigNode or None.")


def get_first_field(data, candidates):
    """对应 MATLAB getFirstField：返回第一个存在字段，否则明确报错。"""
    for name in candidates:
        if isinstance(data, dict) and name in data:
            return data[name]
        if data is not None and hasattr(data, name):
            return getattr(data, name)
    raise TrajectoryPlanningError(
        "plan_rrt_trajectory_fast:MissingTrajectoryField",
        "Control trajectory lacks fields: {}".format(
            ", ".join(str(name) for name in candidates)))


def report_scalar(data, name, default_value):
    """对应 MATLAB reportScalar：仅返回确实为标量的报告字段。"""
    value = _get(data, name, None)
    if value is None or np.asarray(value).size != 1:
        return default_value
    return value


def apply_default_options(options, cfg):
    options = _node(options)
    defaults = {
        "maxTotalTime": cfg.planning.totalTime,
        "rrtTimeBudget": cfg.planning.rrtTime,
        "postprocessReserve": cfg.planning.postProcessTime,
        "maxIterations": cfg.rrt.maxIterations,
        "randomSeed": cfg.rrt.randomSeed,
        "useParallelPortfolio": cfg.rrt.useParallelPortfolio,
        "portfolioWorkerCount": cfg.rrt.portfolioWorkerCount,
        "portfolioSeedStride": cfg.rrt.portfolioSeedStride,
        "guideSampleRate": cfg.rrt.guideSampleRate,
        "oppositeTreeSampleRate": cfg.rrt.oppositeTreeSampleRate,
        "repairSampleRate": cfg.rrt.repairSampleRate,
        "informedSampleRate": cfg.rrt.informedSampleRate,
        "informedCorridorRadius": cfg.rrt.informedCorridorRadius,
        "localTreeSampleRate": cfg.rrt.localTreeSampleRate,
        "localTreeSampleRadius": cfg.rrt.localTreeSampleRadius,
        "maximumGoalBias": cfg.rrt.maximumGoalBias,
        "repairRadius": cfg.rrt.repairRadius,
        "repairQueueLimit": cfg.rrt.repairQueueLimit,
        "repairsPerFailure": cfg.rrt.repairsPerFailure,
        "useLowDiscrepancySampling": cfg.rrt.useLowDiscrepancySampling,
        "adaptiveStepReduction": cfg.rrt.adaptiveStepReduction,
        "minimumAdaptiveStep": cfg.rrt.minimumAdaptiveStep,
        "failurePenaltyDistance": cfg.rrt.failurePenaltyDistance,
        "maximumFailurePenaltyCount": cfg.rrt.maximumFailurePenaltyCount,
        "solutionImprovementTime": cfg.rrt.solutionImprovementTime,
        "goalPreferenceWeight": cfg.rrt.goalPreferenceWeight,
        "tcpPathCostWeight": cfg.rrt.tcpPathCostWeight,
        "duplicateNodeTolerance": cfg.rrt.duplicateNodeTolerance,
        "maximumDirectGoalChecks": cfg.rrt.maximumDirectGoalChecks,
        "maximumConnectExtensionsPerSlice": cfg.rrt.maximumConnectExtensionsPerSlice,
        "maximumConnectTimePerSlice": cfg.rrt.maximumConnectTimePerSlice,
        "portfolioFusionTime": cfg.rrt.portfolioFusionTime,
        "portfolioFusionCandidateCount": cfg.rrt.portfolioFusionCandidateCount,
        "searchResolutionScale": cfg.rrt.searchResolutionScale,
        "maximumSearchJointStep": cfg.rrt.maximumSearchJointStep,
        "searchStepSize": cfg.rrt.extendStep,
        "adaptivePartialExtension": cfg.rrt.adaptivePartialExtension,
        "minimumPartialProgress": cfg.rrt.minimumPartialProgress,
        "guideConfigurations": cfg.rrt.guideConfigurations,
        "startRetractionOffsets": cfg.rrt.startRetractionOffsets,
        "shortcutAttempts": cfg.postprocess.shortcutAttempts,
        "shortcutTimeBudget": cfg.postprocess.shortcutTime,
        "rawValidationTimeBudget": cfg.postprocess.rawValidationTime,
        "minimumTailTime": cfg.postprocess.minimumTailTime,
        "minimumShortcutTime": cfg.postprocess.minimumShortcutTime,
        "minimumSmoothingTime": cfg.postprocess.minimumSmoothingTime,
        "smoothingMethod": cfg.postprocess.smoothingMethod,
        "smoothingSampleCount": cfg.postprocess.smoothingSampleCount,
        "controlPointStep": cfg.postprocess.controlPointStep,
        "smoothingRefinementFactors": cfg.postprocess.smoothingRefinementFactors,
        "smoothingValidationTimeBudget": cfg.postprocess.smoothingValidationTime,
        "fallbackToShortcut": cfg.postprocess.fallbackToShortcut,
        "requireC2Cubic": cfg.postprocess.requireC2Cubic,
        "maximumSmoothedLengthRatio": cfg.postprocess.maximumSmoothedLengthRatio,
        "nonlocalRepeatTolerance": cfg.postprocess.nonlocalRepeatTolerance,
        "desiredTime": cfg.trajectory.desiredTime,
        "maximumExecutionTime": cfg.trajectory.maximumExecutionTime,
        "arrivalLeadArm": cfg.trajectory.arrivalLeadArm,
        "arrivalLeadTime": cfg.trajectory.arrivalLeadTime,
        "maximumArrivalLeadTime": cfg.trajectory.maximumArrivalLeadTime,
        "asynchronousValidationTimeBudget": cfg.trajectory.asynchronousValidationTime,
        "velocityScale": 1.0,
        "accelerationScale": 1.0,
        "enforceMaximumExecutionTime": cfg.trajectory.enforceMaximumExecutionTime,
        "preferTOPPRA": cfg.trajectory.preferTOPPRA,
        "requireTOPPRA": cfg.trajectory.requireTOPPRA,
        "sampleTime": cfg.trajectory.sampleTime,
        "autoScaleIfInfeasible": cfg.trajectory.autoScaleIfInfeasible,
        "timeScaleSafetyFactor": cfg.trajectory.timeScaleSafetyFactor,
        "limitSafetyFactor": cfg.trajectory.limitSafetyFactor,
        "solverSamples": cfg.trajectory.solverSamples,
        "checkToppCollision": cfg.trajectory.checkToppCollision,
        "checkFinalControlCollision": cfg.trajectory.checkFinalControlCollision,
        "finalCollisionTimeBudget": cfg.postprocess.finalCollisionTime,
        "enableFixedBaseCollisionFastPath": cfg.runtime.enableFixedBaseCollisionFastPath,
        "storeTrees": cfg.runtime.storeTrees,
        "returnSimulinkInput": cfg.runtime.returnSimulinkInput,
        "printSummary": cfg.runtime.printSummary,
        "failOnError": cfg.runtime.failOnError,
        "useMultiGoalForest": cfg.rrt.useMultiGoalForest,
        "useCombinedFastSearchCollision": cfg.rrt.useCombinedFastSearchCollision,
    }
    for name, value in defaults.items():
        if not hasattr(options, name) or getattr(options, name) is None:
            setattr(options, name, value)
    for name in (
        "rrtPlanner", "bsplineSmoother", "toppraParameterizer",
        "polylineParameterizer", "controlResampler",
    ):
        if not hasattr(options, name):
            setattr(options, name, None)
    return options


def validate_and_normalize_inputs(q_start, q_goal, cfg, obstacle, options):
    q_start = np.asarray(q_start, dtype=float).reshape(-1)
    q_goal = np.asarray(q_goal, dtype=float)
    if q_goal.ndim == 1:
        q_goal = q_goal.reshape(1, -1)
    n = int(q_start.size)
    if q_goal.ndim != 2 or q_goal.shape[0] == 0 or q_goal.shape[1] != n:
        raise ValueError("q_goal must be non-empty M x {}.".format(n))
    if n != int(cfg.nq):
        raise ValueError("q_start dimension differs from cfg.nq.")
    if not np.all(np.isfinite(q_start)) or not np.all(np.isfinite(q_goal)):
        raise ValueError("q_start/q_goal contain NaN or Inf.")

    if not hasattr(obstacle, "qMin"):
        obstacle.qMin = np.asarray(cfg.qPlanMin, dtype=float).copy()
    if not hasattr(obstacle, "qMax"):
        obstacle.qMax = np.asarray(cfg.qPlanMax, dtype=float).copy()
    if hasattr(obstacle, "weight"):
        weight = obstacle.weight
    elif hasattr(obstacle, "Weight"):
        weight = obstacle.Weight
    else:
        weight = cfg.rrt.distanceWeight
    weight = np.asarray(weight, dtype=float).reshape(-1)
    if weight.size != n or not np.all(np.isfinite(weight)) or np.any(weight <= 0):
        raise ValueError("Joint-space weight is invalid.")
    obstacle.weight = weight.copy()
    obstacle.Weight = weight.copy()
    for field, value in (
        ("stepSize", cfg.rrt.extendStep),
        ("goalBias", cfg.rrt.goalBias),
        ("maxJointStep", cfg.collision.maxJointStep),
        ("validationStep", cfg.collision.validationStep),
        ("maxEdgeSamples", cfg.collision.maxEdgeSamples),
    ):
        if not hasattr(obstacle, field):
            setattr(obstacle, field, value)

    if float(options.maxTotalTime) <= 0 or float(options.rrtTimeBudget) <= 0:
        raise ValueError("Time budgets must be positive.")
    if (
        not np.isfinite(float(options.postprocessReserve))
        or float(options.postprocessReserve) < 0
        or float(options.postprocessReserve) >= float(options.maxTotalTime)
    ):
        raise ValueError("postprocessReserve must lie in [0,maxTotalTime).")
    if float(options.rrtTimeBudget) >= float(options.maxTotalTime):
        warnings.warn("RRT budget may leave no postprocess budget.", RuntimeWarning)
    if float(options.sampleTime) <= 0 or float(options.desiredTime) <= 0:
        raise ValueError("sampleTime and desiredTime must be positive.")
    if (
        not np.isfinite(float(options.velocityScale))
        or not np.isfinite(float(options.accelerationScale))
        or float(options.velocityScale) <= 0.0
        or float(options.accelerationScale) <= 0.0
    ):
        raise ValueError("velocityScale/accelerationScale must be finite positive.")
    if (
        float(options.maximumExecutionTime) <= 0
        or float(options.desiredTime) > float(options.maximumExecutionTime) + np.finfo(float).eps
    ):
        raise ValueError("desiredTime exceeds maximumExecutionTime.")
    if (
        str(options.arrivalLeadArm).lower() not in ("left", "right")
        or not np.isfinite(float(options.arrivalLeadTime))
        or float(options.arrivalLeadTime) < 0.0
        or float(options.arrivalLeadTime) > float(options.maximumArrivalLeadTime)
        or float(options.asynchronousValidationTimeBudget) <= 0.0
    ):
        raise ValueError("Asynchronous arrival configuration is invalid.")
    for name in (
        "requireC2Cubic", "enforceMaximumExecutionTime", "preferTOPPRA",
        "requireTOPPRA", "adaptivePartialExtension",
    ):
        if not isinstance(getattr(options, name), (bool, np.bool_)):
            raise ValueError("{} must be bool.".format(name))
    if options.requireTOPPRA and not options.preferTOPPRA:
        raise ValueError("requireTOPPRA requires preferTOPPRA.")
    if float(options.maximumSmoothedLengthRatio) < 1 or float(options.nonlocalRepeatTolerance) <= 0:
        raise ValueError("Smoothing anti-loop parameters are invalid.")
    if float(options.timeScaleSafetyFactor) < 1:
        raise ValueError("timeScaleSafetyFactor must be >=1.")
    if not 0 < float(options.limitSafetyFactor) <= 1:
        raise ValueError("limitSafetyFactor must lie in (0,1].")
    if float(options.searchStepSize) <= 0 or float(options.minimumPartialProgress) < 0:
        raise ValueError("Search step/progress is invalid.")

    guides = np.asarray(options.guideConfigurations, dtype=float)
    if guides.size == 0:
        guides = np.zeros((0, n), dtype=float)
    elif guides.ndim == 1:
        guides = guides.reshape(1, -1)
    if guides.ndim != 2 or guides.shape[1] != n or not np.all(np.isfinite(guides)):
        raise ValueError("guideConfigurations must be finite M x nq.")
    options.guideConfigurations = guides

    guided_rates = np.asarray([
        options.guideSampleRate, options.oppositeTreeSampleRate,
        options.repairSampleRate, options.informedSampleRate,
    ], dtype=float)
    if (
        not np.all(np.isfinite(guided_rates)) or np.any(guided_rates < 0)
        or float(options.maximumGoalBias) + np.sum(guided_rates) > 1
    ):
        raise ValueError("Sampling probabilities are invalid.")
    if int(options.shortcutAttempts) < 0:
        raise ValueError("shortcutAttempts must be non-negative.")
    positive_budgets = np.asarray([
        options.shortcutTimeBudget, options.rawValidationTimeBudget,
        options.smoothingValidationTimeBudget, options.finalCollisionTimeBudget,
    ], dtype=float)
    if not np.all(np.isfinite(positive_budgets)) or np.any(positive_budgets <= 0):
        raise ValueError("Postprocess budgets must be finite positive.")
    tail_budgets = np.asarray([
        options.minimumTailTime, options.minimumShortcutTime,
        options.minimumSmoothingTime,
    ], dtype=float)
    if (
        not np.all(np.isfinite(tail_budgets)) or np.any(tail_budgets <= 0)
        or float(options.minimumTailTime) >= float(options.maxTotalTime)
    ):
        raise ValueError("Minimum tail budgets are invalid.")
    factors = np.asarray(options.smoothingRefinementFactors, dtype=float).reshape(-1)
    if (
        factors.size == 0 or factors[0] != 1.0 or np.any(factors <= 0)
        or np.any(factors > 1) or not np.all(np.isfinite(factors))
    ):
        raise ValueError("smoothingRefinementFactors are invalid.")
    options.smoothingRefinementFactors = factors
    if int(options.smoothingSampleCount) < 20 or int(options.solverSamples) < 100:
        raise ValueError("Smoothing/TOPPRA sample counts are too small.")
    method = str(options.smoothingMethod).lower().strip()
    if method not in ("none", "cubic", "quintic"):
        raise ValueError("smoothingMethod must be none/cubic/quintic.")
    if options.requireC2Cubic and method != "cubic":
        raise ValueError("Current contract requires cubic smoothing.")
    options.smoothingMethod = method
    return q_start, q_goal, cfg, obstacle, options


def apply_search_environment_inflation(obstacle):
    """对应 MATLAB applySearchEnvironmentInflation。"""
    specifications = list(getattr(
        obstacle, "searchEnvironmentInflation", []))
    if not specifications or not hasattr(obstacle, "fixed"):
        return obstacle
    if not hasattr(obstacle.fixed, "metadata"):
        return obstacle

    import pinocchio as pin
    collision_lib = require_collision_library()
    obstacle.geometryModel = clone_geometry_model(obstacle.geometryModel)
    obstacle.geometryData = pin.GeometryData(obstacle.geometryModel)
    obstacle.fixed = obstacle.fixed.copy()
    obstacle.fixed.env = [item.copy() for item in obstacle.fixed.env]
    obstacle.fixed.metadata = [item.copy() for item in obstacle.fixed.metadata]
    obstacle.env = list(obstacle.fixed.env) + list(obstacle.dynamic.env)
    names = [str(item.name) for item in obstacle.fixed.metadata]

    for specification in specifications:
        name = str(specification.name)
        if name not in names:
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:SearchInflationObjectMissing",
                "Search-inflation object '{}' is absent.".format(name))
        object_index = names.index(name)
        extra_margin = np.asarray(
            specification.extraMargin, dtype=float).reshape(-1)
        if extra_margin.size == 1:
            extra_margin = np.repeat(extra_margin, 3)
        if (extra_margin.size != 3
                or not np.all(np.isfinite(extra_margin))
                or np.any(extra_margin < 0.0)):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:InvalidSearchInflation",
                "Search margin for '{}' must be a finite nonnegative 1x3 vector."
                .format(name))

        metadata = obstacle.fixed.metadata[object_index]
        environment_object = obstacle.fixed.env[object_index]
        planning_size = np.asarray(
            metadata.planningSize, dtype=float).reshape(3) + 2.0 * extra_margin
        geometry_id = int(environment_object.geometryId)
        inflated_geometry = collision_lib.Box(
            *[float(value) for value in planning_size])
        obstacle.geometryModel.geometryObjects[geometry_id].geometry = (
            inflated_geometry)
        environment_object.geometry = inflated_geometry
        environment_object.planningSize = planning_size.copy()
        metadata.planningSize = planning_size.copy()
        obstacle.env[object_index] = environment_object

        fast_data = getattr(obstacle, "fastFixedBaseContact", None)
        if fast_data is not None and hasattr(fast_data, "environment"):
            fast_data.environment[object_index] = environment_object

    return obstacle


def make_search_obstacle(strict_obstacle, options):
    # MATLAB struct赋值具有copy-on-write语义。ConfigNode必须递归复制，
    # 否则下面切换combinedSearchMode会同时污染strict_obstacle，令最终
    # 严格证书错误地沿用仅供候选搜索的宽松后端。
    if isinstance(strict_obstacle, ConfigNode):
        search = strict_obstacle.copy()
    else:
        search = copy.copy(strict_obstacle)
    search = apply_search_environment_inflation(search)
    scaled = np.asarray(strict_obstacle.maxJointStep, dtype=float) * float(
        options.searchResolutionScale)
    search.maxJointStep = np.minimum(
        scaled, np.asarray(options.maximumSearchJointStep, dtype=float))
    if np.asarray(search.maxJointStep).size == 1:
        search.maxJointStep = float(np.asarray(search.maxJointStep).reshape(-1)[0])
    search.stepSize = float(options.searchStepSize)
    search.validationStep = float(strict_obstacle.validationStep) * float(
        options.searchResolutionScale)
    search.maxPlanningTime = float(options.rrtTimeBudget)
    search.randomSeed = int(options.randomSeed)
    search.combinedFastSearchRequested = bool(options.useCombinedFastSearchCollision)
    search.combinedFastSearchExact = True
    if (bool(options.useCombinedFastSearchCollision)
            and hasattr(search, "fastFixedBaseContact")
            and bool(getattr(search.fastFixedBaseContact, "enabled", False))):
        search.fastFixedBaseContact.exactCombinedMode = True
        search.fastFixedBaseContact.combinedSearchMode = True
        search.fastFixedBaseContact.backendMode = (
            "permissive_combined_search_strict_final_certificate")
    return search


def assert_time_budget(total_start, options, stage_name):
    elapsed = _elapsed(total_start)
    if elapsed >= float(options.maxTotalTime):
        raise TrajectoryPlanningError(
            "plan_rrt_trajectory_fast:TimeBudgetExceeded",
            "Before {} elapsed {:.3f}s exceeds {:.3f}s.".format(
                stage_name, elapsed, float(options.maxTotalTime)),
        )


def empty_trajectory(n, cfg):
    trajectory = ConfigNode()
    trajectory.time = np.zeros(0)
    trajectory.position = np.zeros((0, int(n)))
    trajectory.velocity = np.zeros((0, int(n)))
    trajectory.acceleration = np.zeros((0, int(n)))
    trajectory.q = trajectory.position.copy()
    trajectory.dq = trajectory.velocity.copy()
    trajectory.ddq = trajectory.acceleration.copy()
    trajectory.sampleTime = float("nan")
    trajectory.jointNames = [str(name) for name in getattr(cfg, "jointNames", [])]
    return trajectory


def initialize_report(options):
    report = ConfigNode.from_mapping({
        "success": False,
        "message": "",
        "totalTime": float("nan"),
        "withinTimeTarget": False,
        "options": options,
        "stageTime": {
            "rrtSearch": float("nan"), "rawPathValidation": float("nan"),
            "shortcut": float("nan"), "smoothing": float("nan"),
            "finalPathValidation": float("nan"),
            "timeParameterization": float("nan"), "resampling": float("nan"),
            "asynchronousArrival": float("nan"),
        },
        "stageBudget": {
            "rawPathValidation": float("nan"), "shortcut": float("nan"),
            "smoothing": float("nan"),
        },
        "rawPath": np.zeros((0, 0)),
        "shortcutPath": np.zeros((0, 0)),
        "finalGeometricPath": np.zeros((0, 0)),
        "selectedGoalCandidateIndex": float("nan"),
        "selectedGoalCandidatePythonIndex": float("nan"),
        "exceptionIdentifier": "",
    })
    return report


def make_skipped_shortcut_report(path, obstacle, reason):
    path = np.asarray(path, dtype=float)
    length = path_length(path, obstacle.Weight)
    edges = max(0, path.shape[0] - 1)
    return ConfigNode.from_mapping({
        "attempts": 0, "systematicAttempts": 0, "randomAttempts": 0,
        "accepted": 0, "systematicAccepted": 0, "randomAccepted": 0,
        "systematicComplete": False, "edgeTimeouts": 0,
        "rawNodeCount": path.shape[0], "shortNodeCount": path.shape[0],
        "rawLength": length, "shortLength": length,
        "lengthReductionRatio": 0.0, "nodeReductionRatio": 0.0,
        "valid": True, "completed": True, "elapsedTime": 0.0,
        "timedOut": False, "strictCertifiedEdgeCount": 0,
        "strictCertifiedShortcutEdgeCount": 0, "totalEdgeCount": edges,
        "deferredRawEdgeCount": edges, "finalCertificationDeferred": True,
        "skipped": True, "skipReason": str(reason),
        "validation": {
            "reason": "shortcut_skipped_final_certification_deferred",
            "timedOut": False, "elapsedTime": 0.0, "checkedEdges": 0,
            "numberOfEdges": edges, "failedEdgeIndex": float("nan"),
            "numberOfCheckedStates": 0, "edgeDetail": None,
        },
    })


def smooth_selected_path(short_path, obstacle, options):
    method = str(options.smoothingMethod).lower()
    if method == "none":
        final_path = np.asarray(short_path, dtype=float).copy()
        valid, validation = rrt_validate_path(
            final_path, obstacle, float(options.smoothingValidationTimeBudget))
        report = ConfigNode.from_mapping({
            "valid": bool(valid), "degree": 0, "continuity": "polyline",
            "loopFree": True, "validation": validation,
        })
        return final_path, None, report, "none"

    degree = 3 if method == "cubic" else 5
    smoother = resolve_callable(
        options.bsplineSmoother, ".rrt_bspline_smooth", "rrt_bspline_smooth",
        "RRT_BSplineSmooth")
    start = time.time()
    attempts = []
    candidate = np.zeros((0, np.asarray(short_path).shape[1]))
    model = None
    report = ConfigNode.from_mapping({
        "valid": False, "degree": degree, "continuity": "",
        "loopFree": False,
        "validation": {"reason": "smoothing_not_started", "timedOut": False},
    })
    for factor in np.asarray(options.smoothingRefinementFactors).reshape(-1):
        remaining = float(options.smoothingValidationTimeBudget) - _elapsed(start)
        if remaining <= 0.05:
            break
        step = np.asarray(options.controlPointStep, dtype=float) * float(factor)
        candidate, model, report = smoother(
            short_path, obstacle, int(options.smoothingSampleCount), degree,
            step, remaining,
            ConfigNode.from_mapping({
                "maximumLengthRatio": options.maximumSmoothedLengthRatio,
                "nonlocalRepeatTolerance": options.nonlocalRepeatTolerance,
            }),
        )
        validation = _get(report, "validation", ConfigNode())
        attempt = ConfigNode.from_mapping({
            "factor": float(factor), "controlPointStep": float(np.max(step)),
            "valid": bool(_get(report, "valid", False)),
            "reason": str(_get(validation, "reason", "unknown")),
            "timedOut": bool(_get(validation, "timedOut", False)),
            "elapsedTime": float(_get(validation, "elapsedTime", float("nan"))),
        })
        attempts.append(attempt)
        if attempt.valid or attempt.timedOut:
            break
    report.refinementAttempts = attempts
    report.refinementAttemptCount = len(attempts)
    report.selectedRefinementFactor = attempts[-1].factor if attempts else float("nan")
    used = method if bool(_get(report, "valid", False)) else method + "_invalid"
    return np.asarray(candidate, dtype=float), model, report, used

def orient_sample_matrix(matrix, n_samples, n_joints, name):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape == (int(n_samples), int(n_joints)):
        return matrix.copy()
    if matrix.shape == (int(n_joints), int(n_samples)):
        return matrix.T.copy()
    raise TrajectoryPlanningError(
        "plan_rrt_trajectory_fast:InvalidTrajectoryShape",
        "{} must be {}x{} or its transpose.".format(name, n_samples, n_joints),
    )


def asynchronous_certification_path(position, max_joint_step):
    """对应 MATLAB asynchronousCertificationPath。"""
    position = np.asarray(position, dtype=float)
    maximum_step = np.asarray(max_joint_step, dtype=float).reshape(-1)
    if maximum_step.size == 1:
        maximum_step = np.repeat(maximum_step, position.shape[1])
    threshold = 0.75 * maximum_step
    selected = [0]
    accumulated = np.zeros(position.shape[1], dtype=float)
    for sample_index in range(1, position.shape[0]):
        accumulated += np.abs(position[sample_index] - position[sample_index - 1])
        if np.any(accumulated >= threshold):
            selected.append(sample_index)
            accumulated[:] = 0.0
    if selected[-1] != position.shape[0] - 1:
        selected.append(position.shape[0] - 1)
    return position[np.asarray(selected, dtype=int), :]


def apply_asynchronous_arrival(
        trajectory, cfg, obstacle, lead_arm, requested_lead_time,
        maximum_execution_time, validation_time_budget):
    """对应 MATLAB applyAsynchronousArrival。"""
    report = ConfigNode.from_mapping({
        "enabled": False,
        "leadArm": str(lead_arm).lower(),
        "requestedLeadTime": float(requested_lead_time),
        "actualLeadTime": 0.0,
        "leadingArrivalTime": float(trajectory.time[-1]),
        "followingArrivalTime": float(trajectory.time[-1]),
        "collisionFree": True,
        "collisionReport": {
            "reason": "synchronous_geometry_certificate_reused",
            "timedOut": False, "checkedEdges": 0, "numberOfEdges": 0,
            "numberOfCheckedStates": 0, "elapsedTime": 0.0,
        },
        "certificationNodeCount": 0,
    })
    sample_time = float(trajectory.sampleTime)
    lead_samples = int(round(float(requested_lead_time) / sample_time))
    actual_lead_time = lead_samples * sample_time
    report.actualLeadTime = actual_lead_time
    if lead_samples == 0:
        return trajectory, report
    if not np.isfinite(actual_lead_time) or actual_lead_time < 0.0:
        raise TrajectoryPlanningError(
            "plan_rrt_trajectory_fast:InvalidArrivalLeadTime",
            "Asynchronous lead time must be finite and non-negative.")
    lead_arm = str(lead_arm).lower()
    if lead_arm not in ("left", "right"):
        raise TrajectoryPlanningError(
            "plan_rrt_trajectory_fast:InvalidArrivalLeadArm",
            "arrivalLeadArm must be left or right.")

    left_indices = np.asarray(cfg.leftJointIndices, dtype=int).reshape(-1) - 1
    right_indices = np.asarray(cfg.rightJointIndices, dtype=int).reshape(-1) - 1
    if lead_arm == "left":
        leading_indices, following_indices = left_indices, right_indices
    else:
        leading_indices, following_indices = right_indices, left_indices
    original_count = trajectory.time.size
    output_count = original_count + lead_samples
    position = np.zeros((output_count, int(cfg.nq)), dtype=float)
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    position[:, leading_indices] = np.vstack((
        trajectory.position[:, leading_indices],
        np.repeat(trajectory.position[-1:, leading_indices], lead_samples, axis=0)))
    velocity[:, leading_indices] = np.vstack((
        trajectory.velocity[:, leading_indices],
        np.zeros((lead_samples, leading_indices.size))))
    acceleration[:, leading_indices] = np.vstack((
        trajectory.acceleration[:, leading_indices],
        np.zeros((lead_samples, leading_indices.size))))
    position[:, following_indices] = np.vstack((
        np.repeat(trajectory.position[:1, following_indices], lead_samples, axis=0),
        trajectory.position[:, following_indices]))
    velocity[:, following_indices] = np.vstack((
        np.zeros((lead_samples, following_indices.size)),
        trajectory.velocity[:, following_indices]))
    acceleration[:, following_indices] = np.vstack((
        np.zeros((lead_samples, following_indices.size)),
        trajectory.acceleration[:, following_indices]))
    output_time = np.arange(output_count, dtype=float) * sample_time
    if output_time[-1] > float(maximum_execution_time) + sample_time / 2.0:
        raise TrajectoryPlanningError(
            "plan_rrt_trajectory_fast:AsynchronousExecutionTimeExceeded",
            "Asynchronous trajectory exceeds maximumExecutionTime.")

    certificate = asynchronous_certification_path(position, obstacle.maxJointStep)
    report.certificationNodeCount = certificate.shape[0]
    collision_free, collision_report = rrt_validate_path(
        certificate, obstacle, float(validation_time_budget))
    report.collisionFree = bool(collision_free)
    report.collisionReport = collision_report
    if not collision_free:
        raise TrajectoryPlanningError(
            "plan_rrt_trajectory_fast:AsynchronousCollisionValidationFailed",
            "Asynchronous combined trajectory failed strict collision validation: {}".format(
                collision_report.reason))
    trajectory.time = output_time
    trajectory.position = position
    trajectory.velocity = velocity
    trajectory.acceleration = acceleration
    trajectory.q = position.copy()
    trajectory.dq = velocity.copy()
    trajectory.ddq = acceleration.copy()
    report.enabled = True
    report.leadingArrivalTime = (original_count - 1) * sample_time
    report.followingArrivalTime = float(output_time[-1])
    return trajectory, report


def normalize_trajectory_output(control, cfg, sample_time):
    trajectory = ConfigNode()
    trajectory.time = np.asarray(
        get_first_field(control, ["time", "t"]), dtype=float).reshape(-1)
    n_samples = int(trajectory.time.size)
    if n_samples == 0:
        raise TrajectoryPlanningError(
            "plan_rrt_trajectory_fast:EmptyControlTrajectory",
            "Control trajectory is empty.")
    trajectory.position = orient_sample_matrix(
        get_first_field(control, ["position", "q"]),
        n_samples, int(cfg.nq), "position")
    trajectory.velocity = orient_sample_matrix(
        get_first_field(control, ["velocity", "dq", "qd"]),
        n_samples, int(cfg.nq), "velocity")
    trajectory.acceleration = orient_sample_matrix(
        get_first_field(control, ["acceleration", "ddq", "qdd"]),
        n_samples, int(cfg.nq), "acceleration")
    trajectory.q = trajectory.position.copy()
    trajectory.dq = trajectory.velocity.copy()
    trajectory.ddq = trajectory.acceleration.copy()
    trajectory.sampleTime = float(sample_time)
    trajectory.jointNames = [str(name) for name in cfg.jointNames]
    return trajectory


def align_timed_trajectory_to_control_grid(trajectory, report, sample_time, safety_factor):
    """仅做最小整体时间伸缩；不会再次乘 safety_factor。"""
    source_time = np.asarray(trajectory.time, dtype=float).reshape(-1)
    duration = float(source_time[-1] - source_time[0])
    if duration <= 0:
        raise TrajectoryPlanningError(
            "plan_rrt_trajectory_fast:InvalidTimedTrajectoryDuration",
            "Timed trajectory duration must be positive.")
    time_step = np.diff(source_time)
    tolerance = max(1e-12, 128 * np.finfo(float).eps * max(1.0, abs(duration)))
    intervals = int(round(duration / float(sample_time)))
    on_grid = abs(duration - intervals * float(sample_time)) <= tolerance
    uniform = bool(
        time_step.size > 0
        and np.max(np.abs(time_step - float(sample_time))) <= tolerance)
    report.actualTimeBeforeControlGridAlignment = duration
    if on_grid and uniform:
        trajectory.actualTime = duration
        trajectory.sampleTime = float(sample_time)
        trajectory.isUniformTime = True
        report.controlGridAligned = True
        report.controlGridSourceReused = True
        report.controlGridScaleFactor = 1.0
        report.actualTime = duration
        return trajectory, report

    grid_intervals = max(
        1,
        int(np.ceil(duration / float(sample_time) - tolerance / float(sample_time))),
    )
    grid_duration = grid_intervals * float(sample_time)
    scale = grid_duration / duration
    trajectory.time = (source_time - source_time[0]) * scale
    trajectory.velocity = np.asarray(trajectory.velocity, dtype=float) / scale
    trajectory.acceleration = np.asarray(trajectory.acceleration, dtype=float) / (scale ** 2)
    trajectory.actualTime = grid_duration
    trajectory.sampleTime = float(np.median(np.diff(trajectory.time)))
    trajectory.isUniformTime = bool(
        np.max(np.abs(np.diff(trajectory.time) - float(sample_time))) <= tolerance)
    report.controlGridAligned = True
    report.controlGridSourceReused = False
    report.controlGridScaleFactor = scale
    report.actualTime = grid_duration
    for field, divisor in (
        ("timeScaleFactor", scale),
        ("maximumVelocityPerJoint", scale),
        ("maximumAccelerationPerJoint", scale ** 2),
        ("maximumVelocityRatio", scale),
        ("maximumAccelerationRatio", scale ** 2),
    ):
        if hasattr(report, field):
            setattr(report, field, np.asarray(getattr(report, field)) / divisor)
    return trajectory, report


def print_summary(trajectory, report, options):
    print("")
    print("------------ 快速轨迹规划结果 ------------")
    print("规划成功：{}".format(int(report.success)))
    print("RRT搜索时间：{:.3f} s".format(float(report.stageTime.rrtSearch)))
    print("总时间：{:.3f} s".format(float(report.totalTime)))
    print("计算时间目标：{}（目标值 {:.1f} s）".format(
        int(report.withinTimeTarget), float(options.maxTotalTime)))
    if trajectory.time.size:
        print("轨迹点数：{}".format(trajectory.time.size))
        print("轨迹总时长：{:.3f} s".format(float(trajectory.time[-1])))
        print("控制周期：{:.6f} s".format(float(trajectory.sampleTime)))
    print("------------------------------------------")


def plan_rrt_trajectory_fast(q_start, q_goal, cfg, obstacle, options=None):
    options = apply_default_options(options, cfg)
    q_start, q_goal, cfg, obstacle, options = validate_and_normalize_inputs(
        q_start, q_goal, cfg, obstacle, options)
    trajectory = empty_trajectory(q_start.size, cfg)
    report = initialize_report(options)
    total_start = time.time()

    try:
        assert_time_budget(total_start, options, "initialization")
        strict_obstacle = obstacle
        if bool(options.enableFixedBaseCollisionFastPath):
            from .prepare_collision_fast_mode import prepare_collision_fast_mode
            strict_obstacle, fast_report = prepare_collision_fast_mode(
                strict_obstacle, q_start)
        elif (
            hasattr(strict_obstacle, "fastFixedBaseContact")
            and bool(getattr(strict_obstacle.fastFixedBaseContact, "enabled", False))
        ):
            fast_report = ConfigNode.from_mapping({
                "requested": False, "enabled": True,
                "reason": "inherited_prevalidated_fast_mode",
                "backendMode": strict_obstacle.fastFixedBaseContact.backendMode,
            })
        else:
            fast_report = ConfigNode.from_mapping({
                "requested": False, "enabled": False,
                "reason": "disabled_by_option",
            })
        report.fastCollisionReport = fast_report
        search_obstacle = make_search_obstacle(strict_obstacle, options)

        # 1. RRT portfolio.
        assert_time_budget(total_start, options, "RRT search")
        stage_start = time.time()
        remaining_rrt = max(
            0.05,
            float(options.maxTotalTime) - _elapsed(total_start) - float(options.postprocessReserve),
        )
        rrt_options = ConfigNode.from_mapping({
            "maxPlanningTime": min(float(options.rrtTimeBudget), remaining_rrt),
            "randomSeed": int(options.randomSeed),
            "storeTrees": bool(options.storeTrees),
            "printSummary": False,
            "adaptivePartialExtension": options.adaptivePartialExtension,
            "minimumPartialProgress": options.minimumPartialProgress,
            "guideConfigurations": options.guideConfigurations,
            "startRetractionOffsets": options.startRetractionOffsets,
            "guideSampleRate": options.guideSampleRate,
            "oppositeTreeSampleRate": options.oppositeTreeSampleRate,
            "repairSampleRate": options.repairSampleRate,
            "informedSampleRate": options.informedSampleRate,
            "informedCorridorRadius": options.informedCorridorRadius,
            "localTreeSampleRate": options.localTreeSampleRate,
            "localTreeSampleRadius": options.localTreeSampleRadius,
            "maximumGoalBias": options.maximumGoalBias,
            "repairRadius": options.repairRadius,
            "repairQueueLimit": options.repairQueueLimit,
            "repairsPerFailure": options.repairsPerFailure,
            "useLowDiscrepancySampling": options.useLowDiscrepancySampling,
            "adaptiveStepReduction": options.adaptiveStepReduction,
            "minimumAdaptiveStep": options.minimumAdaptiveStep,
            "failurePenaltyDistance": options.failurePenaltyDistance,
            "maximumFailurePenaltyCount": options.maximumFailurePenaltyCount,
            "solutionImprovementTime": options.solutionImprovementTime,
            "goalPreferenceWeight": options.goalPreferenceWeight,
            "tcpPathCostWeight": options.tcpPathCostWeight,
            "duplicateNodeTolerance": options.duplicateNodeTolerance,
            "useParallelPortfolio": options.useParallelPortfolio,
            "portfolioWorkerCount": options.portfolioWorkerCount,
            "portfolioSeedStride": options.portfolioSeedStride,
            "portfolioFusionTime": options.portfolioFusionTime,
            "portfolioFusionCandidateCount": options.portfolioFusionCandidateCount,
            "maximumDirectGoalChecks": options.maximumDirectGoalChecks,
            "maximumConnectExtensionsPerSlice": options.maximumConnectExtensionsPerSlice,
            "maximumConnectTimePerSlice": options.maximumConnectTimePerSlice,
        })
        rrt_planner = resolve_callable(
            options.rrtPlanner, ".rrt_planning_portfolio", "rrt_planning_portfolio",
            "RRT_planning_portfolio")
        rrt_status, raw_path, rrt_info = rrt_planner(
            q_start, q_goal, search_obstacle, int(options.maxIterations), rrt_options)
        report.stageTime.rrtSearch = _elapsed(stage_start)
        report.rrtInfo = rrt_info
        if not bool(rrt_status):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:RRTFailed",
                "RRT-Connect failed: {}".format(
                    _get(rrt_info, "failureReason", "unknown")))
        if (
            hasattr(rrt_info, "connectedGoalCandidatePythonIndex")
            and np.isfinite(float(
                rrt_info.connectedGoalCandidatePythonIndex))
        ):
            report.selectedGoalCandidatePythonIndex = int(
                rrt_info.connectedGoalCandidatePythonIndex)
            report.selectedGoalCandidateIndex = report.selectedGoalCandidatePythonIndex + 1
        elif hasattr(rrt_info, "connectedGoalIndex") and np.isfinite(
            float(rrt_info.connectedGoalIndex)):
            report.selectedGoalCandidateIndex = int(rrt_info.connectedGoalIndex)
            report.selectedGoalCandidatePythonIndex = report.selectedGoalCandidateIndex - 1
        raw_path = np.asarray(raw_path, dtype=float)
        report.rawPath = raw_path.copy()

        # 2. Single-certificate Shortcut.
        assert_time_budget(total_start, options, "certified Shortcut")
        stage_start = time.time()
        remaining_shortcut = (
            float(options.maxTotalTime) - _elapsed(total_start) - float(options.minimumTailTime))
        shortcut_budget = min(float(options.shortcutTimeBudget), max(0.0, remaining_shortcut))
        report.stageBudget.rawPathValidation = shortcut_budget
        report.stageBudget.shortcut = shortcut_budget
        if shortcut_budget >= float(options.minimumShortcutTime):
            short_path, shortcut_report = rrt_shortcut_path(
                raw_path, strict_obstacle, int(options.shortcutAttempts),
                int(options.randomSeed) + 10000, shortcut_budget, False,
                search_obstacle)
        else:
            short_path = raw_path.copy()
            shortcut_report = make_skipped_shortcut_report(
                raw_path, strict_obstacle,
                "insufficient_global_time_for_certified_shortcut")
        report.stageTime.rawPathValidation = float(
            _get(shortcut_report.validation, "elapsedTime", 0.0))
        report.stageTime.shortcut = _elapsed(stage_start)
        report.shortcutReport = shortcut_report
        report.rawPathValidation = shortcut_report.validation
        report.shortcutPath = np.asarray(short_path, dtype=float).copy()
        if not bool(shortcut_report.valid):
            reason = str(_get(shortcut_report.validation, "reason", "unknown"))
            identifier = (
                "plan_rrt_trajectory_fast:CertifiedShortcutTimeout"
                if bool(_get(shortcut_report.validation, "timedOut", False))
                else "plan_rrt_trajectory_fast:CertifiedShortcutInvalid")
            raise TrajectoryPlanningError(identifier, "Shortcut failed: {}".format(reason))

        # 3. Selected smoothing and strict validation.
        assert_time_budget(total_start, options, "B-spline smoothing")
        stage_start = time.time()
        remaining_smoothing = (
            float(options.maxTotalTime) - _elapsed(total_start) - float(options.minimumTailTime))
        smoothing_budget = min(
            float(options.smoothingValidationTimeBudget), max(0.0, remaining_smoothing))
        report.stageBudget.smoothing = smoothing_budget
        if smoothing_budget < float(options.minimumSmoothingTime):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:C2SmoothingBudget",
                "Insufficient strict smoothing budget: {:.3f}s.".format(smoothing_budget))
        smoothing_options = options.copy()
        smoothing_options.smoothingValidationTimeBudget = smoothing_budget
        final_path, spline_model, smoothing_report, smoothing_used = smooth_selected_path(
            short_path, strict_obstacle, smoothing_options)
        report.stageTime.smoothing = _elapsed(stage_start)
        report.smoothingReport = smoothing_report
        report.smoothingMethodRequested = str(options.smoothingMethod)
        report.smoothingMethodUsed = smoothing_used
        report.stageTime.finalPathValidation = 0.0
        report.finalPathValidation = ConfigNode.from_mapping({
            "valid": bool(smoothing_report.valid),
            "source": "smoothing_or_shortcut_validation",
        })
        if not bool(smoothing_report.valid):
            validation = _get(smoothing_report, "validation", ConfigNode())
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:SmoothingInvalid",
                "Smoothing validation failed: {}".format(
                    _get(validation, "reason", "unknown")))

        # 4. TOPP-RA or safe polyline time law.
        assert_time_budget(total_start, options, "TOPP-RA time parameterization")
        stage_start = time.time()
        time_options = ConfigNode.from_mapping({
            "desiredTime": options.desiredTime,
            "sampleTime": options.sampleTime,
            "velocityLimits": float(options.limitSafetyFactor) * float(options.velocityScale) * np.asarray(cfg.qdPlanMax),
            "accelerationLimits": float(options.limitSafetyFactor) * float(options.accelerationScale) * np.asarray(cfg.qddSoftMax),
            "pathWeights": strict_obstacle.weight,
            "autoScaleIfInfeasible": options.autoScaleIfInfeasible,
            "timeScaleSafetyFactor": options.timeScaleSafetyFactor,
            "limitSafetyFactor": options.limitSafetyFactor,
            "solverSamples": options.solverSamples,
            "maximumExecutionTime": options.maximumExecutionTime,
            "enforceMaximumExecutionTime": options.enforceMaximumExecutionTime,
            "preferTOPPRA": options.preferTOPPRA,
            "requireTOPPRA": options.requireTOPPRA,
            "checkCollision": options.checkToppCollision,
        })
        if spline_model is not None:
            parameterizer = resolve_callable(
                options.toppraParameterizer, ".trajectory_time_parameterization_toppra",
                "trajectory_time_parameterization_toppra",
                "trajectory_time_parameterization_toppra")
            timed_trajectory, time_report = parameterizer(
                spline_model, cfg, time_options)
        else:
            parameterizer = resolve_callable(
                options.polylineParameterizer, ".trajectory_time_parameterization_polyline_safe",
                "trajectory_time_parameterization_polyline_safe",
                "trajectory_time_parameterization_polyline_safe")
            timed_trajectory, time_report = parameterizer(
                final_path, cfg, time_options)
        report.timeReport = time_report
        if not bool(time_report.isFeasible):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:TimedTrajectoryInfeasible",
                "Timed trajectory is infeasible.")
        if (
            bool(options.enforceMaximumExecutionTime)
            and float(time_report.actualTime) > float(options.maximumExecutionTime) + float(options.sampleTime) / 2
        ):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:ExecutionTimeExceeded",
                "Feasible trajectory duration {:.3f} s exceeds maximum "
                "execution time {:.3f} s; increase --maximum-execution-time "
                "or use a larger --speed-scale if the robot limits permit.".format(
                    float(time_report.actualTime),
                    float(options.maximumExecutionTime)))
        if (
            hasattr(time_report, "desiredTimeFeasible")
            and not bool(time_report.desiredTimeFeasible)
            and not bool(options.autoScaleIfInfeasible)
        ):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:DesiredTimeInfeasible",
                "Desired time is infeasible and autoscaling is disabled.")
        timed_trajectory, time_report = align_timed_trajectory_to_control_grid(
            timed_trajectory, time_report, float(options.sampleTime),
            float(options.timeScaleSafetyFactor))
        if bool(options.requireTOPPRA) and str(_get(time_report, "timeLaw", "")) != "TOPP-RA":
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:TOPPRARequired",
                "True TOPP-RA is required.")
        if (
            bool(options.enforceMaximumExecutionTime)
            and float(time_report.actualTime) > float(options.maximumExecutionTime) + 1e-12
        ):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:AlignedExecutionTimeExceeded",
                "Control-grid alignment exceeds execution-time contract.")
        time_report.maximumExecutionTime = float(options.maximumExecutionTime)
        time_report.executionTimeRequirementMet = bool(
            float(time_report.actualTime) <= float(options.maximumExecutionTime) + 1e-12)
        report.stageTime.timeParameterization = _elapsed(stage_start)
        report.timeReport = time_report

        # 5. Uniform control resampling and final certificate.
        assert_time_budget(total_start, options, "uniform resampling")
        stage_start = time.time()
        final_budget = min(
            float(options.finalCollisionTimeBudget),
            max(0.05, float(options.maxTotalTime) - _elapsed(total_start)))
        resample_options = ConfigNode.from_mapping({
            "sampleTime": options.sampleTime, "outputFile": "", "saveOutput": False,
            "checkCollision": False, "collisionTimeBudget": final_budget,
            "failOnInvalid": False,
        })
        resampler = resolve_callable(
            options.controlResampler, ".resample_toppra_for_control",
            "resample_toppra_for_control", "resample_toppra_for_control")
        control, resample_report, simulink_input = resampler(
            timed_trajectory, cfg, strict_obstacle, resample_options)

        source_reused = bool(_get(resample_report, "sourceGridReused", False))
        reuse_bspline = bool(
            options.checkFinalControlCollision and spline_model is not None
            and smoothing_report.valid and source_reused)
        reuse_polyline = bool(
            options.checkFinalControlCollision and spline_model is None
            and shortcut_report.valid and str(smoothing_used).startswith("none")
            and source_reused)
        if not bool(options.checkFinalControlCollision):
            collision_free = True
            collision_report = ConfigNode.from_mapping({
                "reason": "collision_check_disabled", "timedOut": False,
                "failedEdgeIndex": float("nan"), "checkedEdges": 0,
                "numberOfEdges": 0, "numberOfCheckedStates": 0,
                "elapsedTime": 0.0,
            })
        elif reuse_bspline:
            collision_free = True
            collision_report = smoothing_report.validation.copy()
            collision_report.originalReason = collision_report.reason
            collision_report.reason = "reused_strict_bspline_geometry_validation"
            collision_report.timedOut = False
            collision_report.elapsedTime = 0.0
        elif reuse_polyline:
            collision_free = True
            collision_report = ConfigNode.from_mapping({
                "reason": "reused_strict_polyline_edge_validation",
                "timedOut": False, "failedEdgeIndex": float("nan"),
                "checkedEdges": 0, "numberOfEdges": max(0, np.asarray(final_path).shape[0] - 1),
                "numberOfCheckedStates": 0, "elapsedTime": 0.0,
            })
        else:
            collision_free, collision_report = rrt_validate_path(
                np.asarray(_get(control, ["position", "q"]), dtype=float),
                strict_obstacle, final_budget)
        resample_report.collisionFree = bool(collision_free)
        resample_report.collisionReport = collision_report
        resample_report.collisionCertificateReused = bool(reuse_bspline or reuse_polyline)
        resample_report.isFeasible = bool(
            resample_report.isUniformTime
            and resample_report.positionFeasible
            and resample_report.velocityFeasible
            and resample_report.accelerationFeasible
            and resample_report.collisionFree
            and resample_report.boundaryConditionsSatisfied)
        if resample_report.isFeasible:
            resample_report.validationMessage = (
                "Uniform control trajectory passed all dynamic, collision and boundary checks.")
        report.stageTime.resampling = _elapsed(stage_start)
        report.resampleReport = resample_report
        if not bool(resample_report.isFeasible):
            raise TrajectoryPlanningError(
                "plan_rrt_trajectory_fast:FinalControlValidationFailed",
                "Final control validation failed: {}".format(
                    _get(collision_report, "reason", "unknown")))

        trajectory = normalize_trajectory_output(control, cfg, float(options.sampleTime))

        # 6. MATLAB 第10阶段：可选双臂异步到达并重新严格认证12维组合轨迹。
        stage_start = time.time()
        remaining_async = max(
            0.05, float(options.maxTotalTime) - _elapsed(total_start) - 0.25)
        asynchronous_budget = min(
            float(options.asynchronousValidationTimeBudget), remaining_async)
        trajectory, asynchronous_report = apply_asynchronous_arrival(
            trajectory, cfg, strict_obstacle,
            options.arrivalLeadArm, options.arrivalLeadTime,
            options.maximumExecutionTime, asynchronous_budget)
        report.stageTime.asynchronousArrival = _elapsed(stage_start)
        report.asynchronousReport = asynchronous_report
        if bool(asynchronous_report.enabled):
            report.resampleReport.collisionFree = bool(
                asynchronous_report.collisionFree)
            report.resampleReport.collisionReport = (
                asynchronous_report.collisionReport)
            report.resampleReport.collisionCertificateReused = False
            report.resampleReport.isFeasible = bool(
                report.resampleReport.isFeasible and
                asynchronous_report.collisionFree)
            report.timeReport.synchronousActualTime = report.timeReport.actualTime
            report.timeReport.actualTime = float(trajectory.time[-1])

        report.success = True
        report.message = (
            "RRT, single-certificate Shortcut, C2 B-spline, TOPP-RA and "
            "uniform resampling succeeded.")
        report.rawPath = raw_path.copy()
        report.shortcutPath = np.asarray(short_path, dtype=float).copy()
        report.finalGeometricPath = np.asarray(final_path, dtype=float).copy()
        report.jointTrajectoryTimed = timed_trajectory
        report.jointTrajectoryToppra = timed_trajectory
        if bool(options.returnSimulinkInput):
            report.simulinkInput = simulink_input
        report.totalTime = _elapsed(total_start)
        report.withinTimeTarget = bool(
            report.totalTime <= float(options.maxTotalTime))
        if bool(options.printSummary):
            print_summary(trajectory, report, options)
        return trajectory, report

    except Exception as exc:
        report.success = False
        report.message = str(exc)
        report.totalTime = _elapsed(total_start)
        report.withinTimeTarget = bool(
            report.totalTime <= float(options.maxTotalTime))
        report.exceptionIdentifier = str(getattr(
            exc, "identifier",
            "{}.{}".format(exc.__class__.__module__, exc.__class__.__name__)))
        if bool(options.printSummary):
            print("")
            print("------------ 快速规划失败 ------------")
            print("原因：{}".format(report.message))
            print("已用总时间：{:.3f} s".format(report.totalTime))
            print("--------------------------------------")
        if bool(options.failOnError):
            raise
        return trajectory, report


applyDefaultOptions = apply_default_options
validateAndNormalizeInputs = validate_and_normalize_inputs
makeSearchObstacle = make_search_obstacle
applySearchEnvironmentInflation = apply_search_environment_inflation
smoothSelectedPath = smooth_selected_path
applyAsynchronousArrival = apply_asynchronous_arrival
asynchronousCertificationPath = asynchronous_certification_path
normalizeTrajectoryOutput = normalize_trajectory_output
alignTimedTrajectoryToControlGrid = align_timed_trajectory_to_control_grid
assertTimeBudget = assert_time_budget
getFirstField = get_first_field
orientSampleMatrix = orient_sample_matrix
emptyTrajectory = empty_trajectory
initializeReport = initialize_report
makeSkippedShortcutReport = make_skipped_shortcut_report
printSummary = print_summary
reportScalar = report_scalar
planRRTTrajectoryFast = plan_rrt_trajectory_fast
