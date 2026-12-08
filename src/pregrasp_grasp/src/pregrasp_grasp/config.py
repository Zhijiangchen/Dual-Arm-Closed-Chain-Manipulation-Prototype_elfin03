#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import numpy as np
import yaml

from dual_elfin03_planner.config_node import ConfigNode


def load_pregrasp_grasp_config(path):
    path = os.path.abspath(os.path.expanduser(str(path)))
    with open(path, "r") as stream:
        raw = yaml.safe_load(stream) or {}
    config = ConfigNode.from_mapping(raw)
    planning = config.planning
    planning.worldXAxis = np.asarray(planning.worldXAxis, dtype=float).reshape(3)
    planning.absolutePathFeedbackGain = np.diag(np.asarray(
        planning.absolutePathFeedbackGainDiagonal, dtype=float).reshape(6))
    planning.relativePathFeedbackGain = np.diag(np.asarray(
        planning.relativePathFeedbackGainDiagonal, dtype=float).reshape(6))
    planning.allowedContactBodyNames = [
        str(value) for value in planning.allowedContactBodyNames]
    config.baseXYZWorld = np.asarray(config.baseXYZWorld, dtype=float).reshape(3)
    config.baseRPYWorld = np.asarray(config.baseRPYWorld, dtype=float).reshape(3)
    return config
