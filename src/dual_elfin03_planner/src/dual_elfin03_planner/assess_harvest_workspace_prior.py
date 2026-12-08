#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import print_function

import copy
import numpy as np
import pinocchio as pin

from .dual_arm_efin3_config import AttrDict, poseFromXYZRPY
from .elfin03_fk import e03_fk as elfin03_fk
from .elfin03_ik import e03_ik as elfin03_ik
from .check_goal_workspace import check_goal_workspace


def assess_harvest_workspace_prior(cfg, obstacle):
    # ASSESS_HARVEST_WORKSPACE_PRIOR Sampled whole-region reachability audit.
    #
    # Geometry is checked at a regular grid including all box corners, faces
    # and centre.  Points passing geometry are then tested for at least one
    # exact-pose IK solution inside planning joint limits.  Environment
    # collision is deliberately excluded from the IK stage: this is a
    # kinematic placement prior, not a replacement for online collision
    # planning.

    region = cfg.environment.harvestRegion
    settings = region.priorCheck
    gridSize = np.asarray(settings.gridSize, dtype=int).reshape(-1)

    axesLocal = [None] * 3
    for axisIndex in range(3):
        axesLocal[axisIndex] = np.linspace(
            -0.5 * region.size[axisIndex],
             0.5 * region.size[axisIndex],
             gridSize[axisIndex])

    # MATLAB ndgrid + (:) uses column-major ordering: X varies fastest.
    x, y, z = np.meshgrid(*axesLocal, indexing='ij')
    pointsLocal = np.column_stack((
        x.ravel(order='F'),
        y.ravel(order='F'),
        z.ravel(order='F')))

    TWorldRegion = poseFromXYZRPY(region.xyz, region.rpy)
    pointsWorldH = np.dot(
        TWorldRegion,
        np.column_stack((pointsLocal, np.ones(pointsLocal.shape[0]))).T)
    pointsWorld = pointsWorldH[:3, :].T.copy()
    numberOfPoints = pointsWorld.shape[0]

    geometryAccepted = np.zeros((numberOfPoints, 1), dtype=bool)
    boundedIK = np.zeros((numberOfPoints, 1), dtype=bool)
    reasons = np.full((numberOfPoints, 1), '', dtype=object)
    ikReasons = np.full((numberOfPoints, 1), '', dtype=object)
    leftGeometryAccepted = np.zeros((numberOfPoints, 1), dtype=bool)
    rightGeometryAccepted = np.zeros((numberOfPoints, 1), dtype=bool)
    leftBoundedIK = np.zeros((numberOfPoints, 1), dtype=bool)
    rightBoundedIK = np.zeros((numberOfPoints, 1), dtype=bool)

    startFK = elfin03_fk(cfg, cfg.qPlanningStart)

    for pointIndex in range(numberOfPoints):
        TGoal = poseFromXYZRPY(
            pointsWorld[pointIndex, :],
            settings.targetRPYWorld)
        leftGeometry = check_goal_workspace(
            cfg, obstacle, TGoal, 'left')
        rightGeometry = check_goal_workspace(
            cfg, obstacle, TGoal, 'right')
        leftGeometryAccepted[pointIndex, 0] = leftGeometry.accepted
        rightGeometryAccepted[pointIndex, 0] = rightGeometry.accepted
        geometryAccepted[pointIndex, 0] = (
            leftGeometry.accepted or rightGeometry.accepted)
        reasons[pointIndex, 0] = (
            u'left:%s; right:%s' % (
                leftGeometry.reason, rightGeometry.reason))

        if not geometryAccepted[pointIndex, 0]:
            continue

        # MATLAB struct value semantics: changing ikOptions must not mutate cfg.ik.
        ikOptions = copy.deepcopy(cfg.ik)
        ikOptions.initialGuess = np.asarray(cfg.qPlanningStart, dtype=float).copy()
        ikOptions.obstacle = []
        ikOptions.maxSolveTime = settings.ikTimePerPoint
        ikOptions.maxSeedConfigurations = settings.ikSeedCount
        ikOptions.maxAttempts = settings.ikSeedCount
        ikOptions.returnFirstValid = True
        ikOptions.maxGoalCandidates = 1
        ikOptions.allowAdaptiveApproach = False
        ikOptions.allowEquivalentToolRoll = False
        ikOptions.allowPositionOnlyFallback = False
        ikOptions.positionOnlyReserveTime = min(
            0.10, 0.25 * settings.ikTimePerPoint)
        ikOptions.numericReserveTime = min(
            0.10, 0.25 * settings.ikTimePerPoint)
        ikOptions.useAnalyticalIK = False
        if leftGeometry.accepted:
            leftDualGoal = np.stack(
                (TGoal, startFK.TWorldRightTCP), axis=2)
            _, leftIKResult = elfin03_ik(
                cfg, leftDualGoal, copy.deepcopy(ikOptions))
            leftBoundedIK[pointIndex, 0] = leftIKResult.success
            leftIKReason = u'%s' % leftIKResult.reason
        else:
            leftIKReason = 'geometry_rejected'

        if rightGeometry.accepted:
            rightDualGoal = np.stack(
                (startFK.TWorldLeftTCP, TGoal), axis=2)
            _, rightIKResult = elfin03_ik(
                cfg, rightDualGoal, copy.deepcopy(ikOptions))
            rightBoundedIK[pointIndex, 0] = rightIKResult.success
            rightIKReason = u'%s' % rightIKResult.reason
        else:
            rightIKReason = 'geometry_rejected'

        boundedIK[pointIndex, 0] = (
            leftBoundedIK[pointIndex, 0] or
            rightBoundedIK[pointIndex, 0])
        ikReasons[pointIndex, 0] = (
            u'left:%s; right:%s' % (leftIKReason, rightIKReason))

    report = AttrDict()
    report.samplePointsWorld = pointsWorld
    report.geometryAccepted = geometryAccepted
    report.boundedIK = boundedIK
    report.leftGeometryAccepted = leftGeometryAccepted
    report.rightGeometryAccepted = rightGeometryAccepted
    report.leftBoundedIK = leftBoundedIK
    report.rightBoundedIK = rightBoundedIK
    report.geometryReasons = reasons
    report.ikReasons = ikReasons
    report.numberOfSamples = numberOfPoints
    report.geometryCoverage = float(np.mean(geometryAccepted))
    report.boundedIKCoverage = float(np.mean(boundedIK))
    report.leftGeometryCoverage = float(np.mean(leftGeometryAccepted))
    report.rightGeometryCoverage = float(np.mean(rightGeometryAccepted))
    report.leftBoundedIKCoverage = float(np.mean(leftBoundedIK))
    report.rightBoundedIKCoverage = float(np.mean(rightBoundedIK))
    report.allGeometryReachable = bool(np.all(geometryAccepted))
    report.allBoundedIKReachable = bool(np.all(boundedIK))
    report.allRegionPriorReachable = (
        report.allGeometryReachable and
        report.allBoundedIKReachable)
    report.failedGeometryPoints = (
        pointsWorld[~geometryAccepted[:, 0], :])
    report.failedIKPoints = (
        pointsWorld[geometryAccepted[:, 0] & ~boundedIK[:, 0], :])
    report.environmentBlockedMask = np.asarray(
        [('goal_tool_inside_environment_obstacle' in reason)
         for reason in reasons[:, 0]], dtype=bool).reshape(-1, 1)
    report.environmentBlockedCount = int(
        np.count_nonzero(report.environmentBlockedMask))
    report.baseAdjustmentApplicable = (
        report.environmentBlockedCount == 0)
    if report.baseAdjustmentApplicable:
        report.suggestedBaseXYZWorld = suggestBasePlacement(
            cfg, region, settings)
    else:
        report.suggestedBaseXYZWorld = np.array([np.nan, np.nan, np.nan])

    return report


def suggestBasePlacement(cfg, region, settings):

    qRobot = np.asarray(cfg.robotReferenceConfiguration, dtype=float).reshape(-1).copy()
    qRobot[np.asarray(cfg.planningToRobotIndices, dtype=int)] = cfg.qHome
    workspaceBodies = [
        str(cfg.manufacturer.leftWorkspaceCenterBody),
        str(cfg.manufacturer.rightWorkspaceCenterBody)]
    workspaceCenters = np.zeros((2, 3), dtype=float)
    pin.forwardKinematics(cfg.robot.model, cfg.robot.data, qRobot)
    pin.updateFramePlacements(cfg.robot.model, cfg.robot.data)
    for armIndex in range(2):
        # Pinocchio retains URDF fixed/moving links as BODY frames.
        frameId = cfg.robot.model.getFrameId(
            workspaceBodies[armIndex], pin.FrameType.BODY)
        TWorldCenter = np.asarray(
            cfg.robot.data.oMf[frameId].homogeneous, dtype=float)
        workspaceCenters[armIndex, :] = TWorldCenter[:3, 3].T

    regionCenter = np.asarray(region.xyz, dtype=float).reshape(-1)
    centerDistance = np.linalg.norm(
        workspaceCenters - regionCenter, axis=1)
    nearestArmIndex = int(np.argmin(centerDistance))
    currentCenter = workspaceCenters[nearestArmIndex, :]
    direction = regionCenter - currentCenter

    if np.linalg.norm(direction) < 1e-9:
        # Preserve the MATLAB reference verbatim. See conversion note:
        # cfg.frames.TWorldBase is not defined in the supplied config file.
        direction = np.asarray(cfg.frames.TWorldBase, dtype=float)[:3, 0].T
    unitDirection = direction / np.linalg.norm(direction)

    halfDiagonal = 0.5 * np.linalg.norm(region.size)
    halfRadialDiagonal = 0.5 * np.linalg.norm(region.size[:2])
    minimumDistance = (
        cfg.manufacturer.workspaceInnerCylinderRadius +
        halfRadialDiagonal + settings.placementMargin)
    maximumDistance = (
        cfg.manufacturer.maximumReach -
        halfDiagonal - settings.placementMargin)

    if maximumDistance <= 0:
        suggested = np.array([np.nan, np.nan, np.nan])
        return suggested

    desiredDistance = min(max(
        np.linalg.norm(direction), minimumDistance), maximumDistance)
    suggestedCenter = (
        regionCenter - unitDirection * desiredDistance)
    baseShift = suggestedCenter - currentCenter
    suggested = np.asarray(cfg.frames.baseXYZWorld, dtype=float) + baseShift

    return suggested
