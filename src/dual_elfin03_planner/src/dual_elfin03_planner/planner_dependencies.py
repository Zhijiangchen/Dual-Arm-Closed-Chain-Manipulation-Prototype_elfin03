# -*- coding: utf-8 -*-
"""
尚未转换的规划阶段依赖管理。

当前已完整转换：
    机器人模型、配置、FK、IK、碰撞、状态/边/路径验证、Shortcut；
    check_goal_workspace；预算型/Portfolio RRT；B样条；时间参数化；
    固定周期重采样与世界目标总入口。

本模块继续用于未来可选算法依赖的显式解析。

本模块的原则是：
    不伪造算法；
    不静默跳过安全检查；
    缺少依赖时返回明确、可定位的错误。
"""

from __future__ import absolute_import, division, print_function

import importlib


def _absolute_module_name(module_name):
    """Resolve package-local names without Python 2 relative-import state."""
    module_name = str(module_name)
    if not module_name.startswith("."):
        return module_name

    # Catkin's generated Python 2 relay __init__.py executes source files and
    # can leave __package__ unset.  All optional planner dependencies live in
    # this ROS package, so resolve the one-dot names explicitly.  This changes
    # only import mechanics; the selected MATLAB-equivalent algorithm is the
    # same callable as before.
    package_name = __package__
    if not package_name:
        package_name = __name__.rpartition(".")[0]
    if not package_name:
        package_name = "dual_elfin03_planner"

    leading_dots = len(module_name) - len(module_name.lstrip("."))
    if leading_dots != 1:
        raise ImportError(
            "Only package-local dependency names are supported: '{}'".format(
                module_name
            )
        )
    return "{}.{}".format(package_name, module_name[1:])


class MissingPlannerDependency(RuntimeError):
    """规划链路所需模块尚未转换或不可导入。"""

    def __init__(self, dependency_name, detail=""):
        self.dependency_name = str(dependency_name)
        self.detail = str(detail)

        message = (
            "Required planner dependency '{}' is not available."
        ).format(self.dependency_name)

        if self.detail:
            message = "{} {}".format(message, self.detail)

        RuntimeError.__init__(self, message)


def resolve_callable(
    explicit_callable,
    module_name,
    function_name,
    dependency_name=None,
):
    """
    优先使用调用者显式传入的函数，否则尝试导入包内后续模块。
    """
    if explicit_callable is not None:
        if not callable(explicit_callable):
            raise TypeError(
                "{} must be callable.".format(function_name)
            )
        return explicit_callable

    if dependency_name is None:
        dependency_name = function_name

    try:
        module = importlib.import_module(
            _absolute_module_name(module_name)
        )
    except Exception as exc:
        raise MissingPlannerDependency(
            dependency_name,
            "Import failed: {}".format(exc),
        )

    callback = getattr(module, function_name, None)
    if callback is None or not callable(callback):
        raise MissingPlannerDependency(
            dependency_name,
            "Function '{}.{}' was not found.".format(
                module_name,
                function_name,
            ),
        )

    if bool(getattr(callback, "_is_placeholder", False)):
        raise MissingPlannerDependency(
            dependency_name,
            getattr(
                callback,
                "_placeholder_reason",
                "The current implementation is a placeholder.",
            ),
        )

    return callback
