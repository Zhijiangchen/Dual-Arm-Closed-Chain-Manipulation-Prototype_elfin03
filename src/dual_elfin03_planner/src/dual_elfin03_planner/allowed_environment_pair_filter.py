#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compile MATLAB's explicit robot/environment contact whitelist."""
from __future__ import absolute_import, division, print_function


def resolve_allowed_base_contact_pairs(body_names, object_names):
    """Expand MATLAB's allowed base-body/object lists into exact pairs."""
    return set(
        (str(body_name), str(object_name))
        for body_name in body_names
        for object_name in object_names
    )


def resolve_allowed_environment_pairs(pairs, robot_names, environment_names):
    """Validate and normalize the configured N-by-2 contact whitelist."""
    resolved = set()
    if pairs is None:
        return resolved

    robot_names = set(str(name) for name in robot_names)
    environment_names = set(str(name) for name in environment_names)
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(
                "collision_backend_check:InvalidAllowedEnvironmentPairs: "
                "allowedEnvironmentContactPairs必须是N×2字符串数组。"
            )
        body_name = str(pair[0])
        environment_name = str(pair[1])
        if (body_name not in robot_names or
                environment_name not in environment_names):
            raise ValueError(
                "collision_backend_check:UnknownAllowedEnvironmentPair: "
                "允许接触对不存在：%s <-> %s。" %
                (body_name, environment_name)
            )
        resolved.add((body_name, environment_name))
    return resolved


def metadata_is_allowed_environment_pair(metadata, allowed_pairs):
    """Return true only for one explicitly whitelisted environment pair."""
    return (
        str(metadata.kind) == "environment"
        and (str(metadata.robotBodyName), str(metadata.environmentName))
        in allowed_pairs
    )
