# -*- coding: utf-8 -*-
"""RRT_planning_portfolio.m 的 Python 对应实现。

在原 Python portfolio 基础上修改；不修改普通 / budgeted RRT。
针对两台 Elfin03 (6 + 6 DOF) 的双臂，关节维数由 q_start / obstacle
决定，不硬编码机器人自由度或关节顺序。

MATLAB 与 Python 对应关系：
    parfeval / fetchNext       -> ProcessPoolExecutor.submit / wait(FIRST_COMPLETED)
    onCleanup(cancel...)       -> try/finally + Future.cancel()（尽力取消）
    RRT_ValidatePath           -> rrt_validate_path
    MATLAB tree.parent == 0    -> Python tree.parent == -1
    MATLAB goalIndex 从 1 开始 -> Python goalIndex 仍从 1 开始；另给 0-based 辅助索引

注意：Pinocchio 模型、跨进程可序列化性以及碰撞验证均取决于项目中的
get_rrt_parallel_pool、rrt_planning_budgeted 和 rrt_validate_path 实现。
MATLAB parfeval 的运行中任务取消与 Python Future.cancel() 不完全等价。
"""
from __future__ import absolute_import, division, print_function

import copy
import math
import pickle
import time

import numpy as np

from .config_node import ConfigNode
from .path_validation import rrt_validate_path
from .prepare_rrt_parallel_pool import get_rrt_parallel_pool
from .rrt_planning_budgeted import rrt_planning_budgeted

try:
    from concurrent.futures import FIRST_COMPLETED, wait
except ImportError:
    FIRST_COMPLETED = None
    wait = None


_clock = getattr(time, "monotonic", time.time)


def _node(value):
    """沿用现有 ConfigNode/dict 接口，避免修改调用方。"""
    if value is None:
        return ConfigNode()
    if isinstance(value, ConfigNode):
        return value.copy()
    if isinstance(value, dict):
        return ConfigNode.from_mapping(value)
    if hasattr(value, "copy"):
        return value.copy()
    raise TypeError("options must be dict or ConfigNode.")


def _copy_obstacle(obstacle):
    """对应 MATLAB workerObstacle = obstacle 的值语义。

    只需要为 specializeWorker 会修改的两层子结构创建副本；
    不深拷贝 Pinocchio/HPP-FCL 机器人，以免复制不可复制的 C++ 对象。
    """
    result = copy.copy(obstacle)
    for name in ("dynamicDomain", "bridgeTest"):
        if hasattr(result, name):
            nested = getattr(result, name)
            if isinstance(nested, dict):
                nested = ConfigNode.from_mapping(nested)
            else:
                nested = copy.copy(nested)
            setattr(result, name, nested)
    return result


def _specialize(obstacle, options, index):
    """对应 MATLAB specializeWorker(obstacle, options, workerIndex)。

    Python worker index 从 0 开始，所以 0/1/2/3 分别对应 MATLAB 1/2/3/4。
    调整采样分布，不固定任何关节次序、路径点或动作基元。
    """
    worker_obstacle = _copy_obstacle(obstacle)
    worker_options = _node(options)
    mode = 1 + (int(index) % 4)

    if mode == 2:
        # 广域探索：为整个关节空间的低差异采样保留较大概率。
        worker_obstacle.stepSize = min(float(worker_obstacle.stepSize), 0.085)
        worker_obstacle.dynamicDomain.enabled = False
        worker_obstacle.bridgeTest.enabled = False
        worker_options.maximumGoalBias = 0.08
        worker_options.oppositeTreeSampleRate = 0.05
        worker_options.repairSampleRate = 0.05
        worker_options.informedSampleRate = 0.03
        worker_options.localTreeSampleRate = 0.05
    elif mode == 3:
        # 碰撞边界探索 / Dynamic-Domain。
        worker_obstacle.stepSize = min(float(worker_obstacle.stepSize), 0.055)
        worker_options.minimumAdaptiveStep = min(
            float(worker_options.minimumAdaptiveStep), 0.018
        )
        worker_obstacle.dynamicDomain.enabled = True
        worker_obstacle.bridgeTest.enabled = False
        worker_options.repairSampleRate = 0.16
        worker_options.localTreeSampleRate = 0.18
    elif mode == 4:
        # 窄通道探索 / bridge test。
        worker_obstacle.stepSize = min(float(worker_obstacle.stepSize), 0.075)
        worker_obstacle.dynamicDomain.enabled = False
        worker_obstacle.bridgeTest.enabled = True
        worker_options.maximumGoalBias = 0.08
        worker_options.oppositeTreeSampleRate = 0.06
        worker_options.repairSampleRate = 0.08
        worker_options.informedSampleRate = 0.04
        worker_options.localTreeSampleRate = 0.06
    # mode == 1：原配置不变。
    return worker_obstacle, worker_options


def _worker(args):
    """使用顶层函数以兼容 ProcessPoolExecutor 的 pickle 规则。"""
    return rrt_planning_budgeted(*args)


def _trace(tree, index):
    """对应 MATLAB tracePortfolioTree；Python 根节点 parent = -1。"""
    index = int(index)
    indices = [index]
    while int(tree.parent[indices[0]]) != -1:
        indices.insert(0, int(tree.parent[indices[0]]))
    return np.asarray(tree.V, dtype=float)[indices, :]


def _scalar(info, name, fallback):
    """对应 MATLAB readScalar：缺失、非标量或非有限值时使用 fallback。"""
    if info is None:
        return fallback
    if isinstance(info, dict):
        value = info.get(name, fallback)
    else:
        value = getattr(info, name, fallback)
    try:
        arr = np.asarray(value, dtype=float)
        if arr.size == 1 and np.isfinite(arr.reshape(-1)[0]):
            return float(arr.reshape(-1)[0])
    except (TypeError, ValueError, OverflowError):
        pass
    return fallback


def _weight(obstacle):
    """对应 MATLAB isfield(weight)/else Weight；不要使用急切求值的 getattr 默认参数。"""
    if hasattr(obstacle, "weight"):
        raw = obstacle.weight
    elif hasattr(obstacle, "Weight"):
        raw = obstacle.Weight
    else:
        raise ValueError("obstacle must provide weight or Weight.")
    weights = np.asarray(raw, dtype=float).reshape(-1)
    number_of_joints = np.asarray(obstacle.qMin).size
    if (weights.size != number_of_joints or not np.all(np.isfinite(weights))
            or np.any(weights <= 0.0)):
        raise ValueError("obstacle.weight/Weight must be a positive nq-vector.")
    return weights


def _empty_fusion_info(obstacle):
    return ConfigNode.from_mapping({
        "success": False,
        "failureReason": "portfolio_forest_stitch_failed",
        "connectedGoalIndex": float("nan"),
        # 额外保留 Python 的 0-based 访问便利字段。
        "connectedGoalCandidatePythonIndex": float("nan"),
        "checkedCandidates": 0,
        "candidateCount": 0,
        "searchTime": 0.0,
        "portfolioFusion": ConfigNode(),
    })


def _stitch(infos, obstacle, budget, max_candidates):
    """对应 MATLAB stitchPortfolioForests：只验证跨森林连接边。

    worker 返回的树边已由 budgeted RRT 验证；融合不会引入人为路标。
    候选顺序与 MATLAB 相同：按起点树、终点树和节点顺序收集，按距离升序。
    """
    started = _clock()
    report = _empty_fusion_info(obstacle)
    n = np.asarray(obstacle.qMin).size
    path = np.zeros((0, n), dtype=float)
    starts = []
    goals = []

    for worker_info in infos:
        if worker_info is None:
            continue
        if isinstance(worker_info, dict):
            start_tree = worker_info.get("GStart")
            goal_tree = worker_info.get("GGoal")
        else:
            start_tree = getattr(worker_info, "GStart", None)
            goal_tree = getattr(worker_info, "GGoal", None)
        if start_tree is None or goal_tree is None:
            continue
        if (not hasattr(start_tree, "V") or not hasattr(goal_tree, "V")
                or np.asarray(start_tree.V).size == 0
                or np.asarray(goal_tree.V).size == 0):
            continue
        starts.append(start_tree)
        goals.append(goal_tree)

    if not starts or not goals or float(budget) <= 0.0:
        report.searchTime = _clock() - started
        return False, path, report

    weights = _weight(obstacle)
    candidates = []
    for start_index, start_tree in enumerate(starts):
        for goal_index, goal_tree in enumerate(goals):
            for start_node, q_start_node in enumerate(start_tree.V):
                delta = np.asarray(goal_tree.V, dtype=float) - q_start_node
                distances = np.sqrt(np.sum(delta * delta * weights, axis=1))
                goal_node = int(np.argmin(distances))
                candidates.append((
                    float(distances[goal_node]),
                    start_index, start_node, goal_index, goal_node,
                ))

    # sort 是稳定排序：同距离候选保留 MATLAB 中原来的遍历次序。
    candidates.sort(key=lambda candidate: candidate[0])
    candidates = candidates[:int(max_candidates)]
    report.candidateCount = len(candidates)

    for candidate_index, candidate in enumerate(candidates, start=1):
        remaining = float(budget) - (_clock() - started)
        if remaining <= 0.0:
            break
        distance, start_index, start_node, goal_index, goal_node = candidate
        start_tree = starts[start_index]
        goal_tree = goals[goal_index]
        report.checkedCandidates = candidate_index

        connector = np.vstack((
            start_tree.V[start_node, :], goal_tree.V[goal_node, :],
        ))
        connector_free, _ = rrt_validate_path(
            connector, obstacle, min(remaining, 0.20)
        )
        if not connector_free:
            continue

        start_path = _trace(start_tree, start_node)
        goal_path = _trace(goal_tree, goal_node)
        path = np.vstack((start_path, np.flipud(goal_path)))
        report.success = True
        report.failureReason = ""
        # budgeted RRT 的 Python goalIndex 已保留 MATLAB 1-based 语义。
        report.connectedGoalIndex = int(goal_tree.goalIndex[goal_node])
        report.connectedGoalCandidatePythonIndex = report.connectedGoalIndex - 1
        report.startTreeNodes = int(start_tree.V.shape[0])
        report.goalTreeNodes = int(goal_tree.V.shape[0])
        report.totalTreeNodes = report.startTreeNodes + report.goalTreeNodes
        report.minimumTreeDistance = distance
        report.portfolioFusion = ConfigNode.from_mapping({
            "used": True,
            "connectorDistance": distance,
            "checkedCandidates": candidate_index,
        })
        break

    report.searchTime = _clock() - started
    return bool(report.success), path, report


def _attach(info, parallel, workers, seeds, status):
    """对应 MATLAB attachPortfolioInfo。"""
    if info is None:
        info = ConfigNode()
    elif isinstance(info, dict):
        info = ConfigNode.from_mapping(info)
    info.portfolioEnabled = int(workers) > 1
    info.portfolioParallelUsed = bool(parallel)
    info.portfolioWorkerCount = int(workers)
    info.portfolioSeeds = np.asarray(seeds, dtype=int).reshape(-1)
    info.portfolioSuccess = bool(status)
    if not hasattr(info, "portfolioWinner"):
        info.portfolioWinner = int(bool(status))
    return info


def _cancel_unfinished(futures):
    """Python Future.cancel 对已经在执行的进程任务只能尽力取消。"""
    for future in futures:
        if not future.done():
            future.cancel()


def _validate_portfolio_options(options):
    workers_number = float(options.portfolioWorkerCount)
    if not np.isfinite(workers_number):
        raise ValueError("options.portfolioWorkerCount must be finite.")
    return max(1, int(math.floor(workers_number)))


def _validate_parallel_options(options):
    """串行回退不要求并行专用字段，与 MATLAB 的早返回保持一致。"""
    seed_stride = float(options.portfolioSeedStride)
    seed = float(options.randomSeed)
    if (not np.isfinite(seed) or seed != math.floor(seed)
            or not np.isfinite(seed_stride) or seed_stride != math.floor(seed_stride)):
        raise ValueError("portfolio seeds and seed stride must be integers.")
    fusion_time = float(options.portfolioFusionTime)
    if not np.isfinite(fusion_time) or fusion_time < 0.0:
        raise ValueError("options.portfolioFusionTime must be finite and non-negative.")
    maximum_candidates = float(options.portfolioFusionCandidateCount)
    if (not np.isfinite(maximum_candidates) or maximum_candidates < 0.0
            or maximum_candidates != math.floor(maximum_candidates)):
        raise ValueError("portfolioFusionCandidateCount must be a non-negative integer.")


def rrt_planning_portfolio(q_start, q_goal, obstacle, max_iterations, options):
    """MATLAB RRT_planning_portfolio(qStart,qGoal,obstacle,maxIterations,options)。

    与 MATLAB 一样：没有已准备好的并行池或只有一个 worker 时，只运行
    一次 rrt_planning_budgeted；多 worker 时独立搜索，首个成功结果返回，
    全部完成但均失败时尝试融合已验证的树。
    """
    options = _node(options)
    worker_count = _validate_portfolio_options(options)
    portfolio_started = _clock()

    # MATLAB: pool=gcp('nocreate')。这里只获取已准备好的并行池，不新建。
    try:
        executor, pool_worker_count = get_rrt_parallel_pool()
    except Exception:
        executor, pool_worker_count = None, 0
    parallel_ready = bool(
        options.useParallelPortfolio
        and executor is not None
        and pool_worker_count >= worker_count
        and wait is not None
    )

    if not parallel_ready or worker_count == 1:
        status, path, base_info = rrt_planning_budgeted(
            q_start, q_goal, obstacle, max_iterations, options
        )
        info = _attach(base_info, False, 1, [options.randomSeed], status)
        return status, path, info

    _validate_parallel_options(options)
    seeds = [
        int(options.randomSeed + options.portfolioSeedStride * i)
        for i in range(worker_count)
    ]
    # 先构造所有 worker 的独立运行参数，避免已派发部分任务后发现参数
    # 不可 pickle 而在本进程又额外启动一个与其并发的串行规划。
    worker_payloads = []
    try:
        for index in range(worker_count):
            worker_options = _node(options)
            worker_options.randomSeed = seeds[index]
            worker_options.storeTrees = True
            worker_options.maxPlanningTime = max(
                0.05,
                float(options.maxPlanningTime) - float(options.portfolioFusionTime),
            )
            worker_obstacle, worker_options = _specialize(
                obstacle, worker_options, index
            )
            payload = (
                q_start, q_goal, worker_obstacle, max_iterations, worker_options,
            )
            # 原 Python 实现的在线前 pickle 检查；每个 worker 的特化副本
            # 也做相同检查。
            pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            worker_payloads.append(payload)
    except Exception as exc:
        status, path, base_info = rrt_planning_budgeted(
            q_start, q_goal, obstacle, max_iterations, options
        )
        info = _attach(base_info, False, 1, [options.randomSeed], status)
        info.portfolioFallbackReason = "parallel_payload_unavailable:{}".format(exc)
        return status, path, info

    futures = []
    try:
        for payload in worker_payloads:
            futures.append(executor.submit(_worker, payload))
    except Exception as exc:
        _cancel_unfinished(futures)
        if futures:
            raise RuntimeError(
                "Portfolio worker submission failed after some tasks were sent: {}".format(exc)
            )
        status, path, base_info = rrt_planning_budgeted(
            q_start, q_goal, obstacle, max_iterations, options
        )
        info = _attach(base_info, False, 1, [options.randomSeed], status)
        info.portfolioFallbackReason = "parallel_submission_unavailable:{}".format(exc)
        return status, path, info

    infos = [None] * worker_count
    completed = np.zeros(worker_count, dtype=bool)
    winner = float("nan")
    status = False
    path = np.zeros((0, np.asarray(q_start).size), dtype=float)
    pending = set(futures)

    try:
        # MATLAB fetchNext 按完成时间逐个领取；一次 wait 可能返回多个已
        # 完成结果，在同一批内按 worker 序号处理，保证确定的结果记录。
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda item: futures.index(item)):
                worker_index = futures.index(future)
                completed[worker_index] = True
                try:
                    worker_status, worker_path, worker_info = future.result()
                except Exception as exc:
                    worker_status = False
                    worker_path = np.zeros_like(path)
                    worker_info = ConfigNode.from_mapping({
                        "failureReason": "portfolio_worker_exception:{}".format(exc),
                        "minimumTreeDistance": float("inf"),
                    })
                infos[worker_index] = worker_info
                if worker_status and not status:
                    status = True
                    path = worker_path
                    winner = worker_index + 1  # MATLAB workerIndex (1-based)
                    break
            if status:
                break

        if status:
            base_info = infos[int(winner) - 1]
        else:
            completed_indices = [
                index for index, is_completed in enumerate(completed)
                if is_completed
            ]
            if not completed_indices:
                base_info = ConfigNode.from_mapping({
                    "failureReason": "parallel_portfolio_no_completed_worker"
                })
            else:
                best_index = min(
                    completed_indices,
                    key=lambda index: _scalar(
                        infos[index], "minimumTreeDistance", float("inf")
                    ),
                )
                base_info = infos[best_index]

            fusion_budget = max(
                0.0,
                float(options.maxPlanningTime) - (_clock() - portfolio_started),
            )
            fusion_status, fusion_path, fusion_info = _stitch(
                infos,
                obstacle,
                min(float(options.portfolioFusionTime), fusion_budget),
                int(options.portfolioFusionCandidateCount),
            )
            if fusion_status:
                status = True
                path = fusion_path
                base_info = fusion_info
                winner = 0  # MATLAB 用 0 表示森林融合成功。
            else:
                if isinstance(base_info, dict):
                    base_info = ConfigNode.from_mapping(base_info)
                base_info.portfolioFusion = fusion_info

        info = _attach(base_info, True, worker_count, seeds, status)
        info.portfolioWinner = winner
        info.portfolioCompleted = completed
        info.portfolioWorkerInfo = infos
        return status, path, info
    finally:
        # MATLAB onCleanup/cancelUnfinished 的对应处理。
        _cancel_unfinished(futures)


# 保留 MATLAB 风格的公开函数名。
RRT_planning_portfolio = rrt_planning_portfolio
