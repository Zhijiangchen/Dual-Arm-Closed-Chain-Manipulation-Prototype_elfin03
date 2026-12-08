#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MATLAB-struct-compatible obstacle overlay for final path validation."""
from __future__ import absolute_import, division, print_function


def validation_obstacle_with_allowed_contacts(obstacle, allowed_pairs):
    """Shallow-copy configuration fields while preserving runtime handles.

    MATLAB's ``validationObstacle = obstacle`` does not clone the robot and
    collision-engine handles.  A Python recursive copy is both semantically
    different and prohibitively expensive for Pinocchio/HPP-FCL objects.
    """
    try:
        validation_obstacle = obstacle.__class__()
    except TypeError:
        validation_obstacle = {}
    validation_obstacle.update(obstacle)
    pairs = [[str(pair[0]), str(pair[1])] for pair in allowed_pairs]
    if hasattr(validation_obstacle, "__setattr__") and not isinstance(
            validation_obstacle, dict):
        validation_obstacle.allowedEnvironmentContactPairs = pairs
    else:
        validation_obstacle["allowedEnvironmentContactPairs"] = pairs
    return validation_obstacle
