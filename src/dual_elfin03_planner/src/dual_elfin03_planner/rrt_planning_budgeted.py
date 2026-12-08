# -*- coding: utf-8 -*-
"""RRT_planning_budgeted.m 的 Python 对应实现（基于原有 Python 版本修改）。

双 Elfin03：每臂 6 DOF，总 12 DOF；q 顺序由 obstacle/planningToRobotIndices 决定。
保留 Pinocchio/HPP-FCL 状态有效性接口与原函数调用方式。
这是独立算法文件，不修改 rrt_connect.py。
"""
from __future__ import absolute_import, division, print_function
import time
import math
import numpy as np
from .config_node import ConfigNode
from .rrt_StateValid import rrt_state_valid

# MATLAB tic/toc 对应单调时钟；旧 Python 没有 monotonic 时退回 time.time。
_clock = getattr(time, "monotonic", time.time)

_PRIMES=np.asarray([2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71],dtype=int)

def _node(x):
    if x is None:return ConfigNode()
    if isinstance(x,ConfigNode):return x.copy()
    if isinstance(x,dict):return ConfigNode.from_mapping(x)
    raise TypeError("options must be dict/ConfigNode.")

def _state(q, obstacle):
    """与 MATLAB RRT_StateValid 双输出接口一致，同时兼容 Python bool 回调。"""
    if hasattr(obstacle, "is_state_valid"):
        outcome = obstacle.is_state_valid(q)
    elif callable(getattr(obstacle, "stateValidityCallback", None)):
        outcome = obstacle.stateValidityCallback(np.asarray(q, dtype=float))
    else:
        outcome = rrt_state_valid(q, obstacle)
    if isinstance(outcome, tuple):
        if len(outcome) != 2:
            raise ValueError("State validity callback must return bool or (bool, detail).")
        valid, detail = outcome
    else:
        valid, detail = outcome, None
    valid = bool(valid)
    if detail is None:
        detail = ConfigNode.from_mapping({"reason": "valid" if valid else "invalid"})
    elif isinstance(detail, dict):
        detail = ConfigNode.from_mapping(detail)
    if not hasattr(detail, "reason"):
        try:
            detail.reason = "valid" if valid else "invalid"
        except (AttributeError, TypeError):
            detail = ConfigNode.from_mapping({"reason": "valid" if valid else "invalid", "detail": detail})
    return valid, detail

def _dist(a,b,w):
    d=np.asarray(b)-np.asarray(a); return float(np.sqrt(np.sum(w*d*d)))

def _defaults(options, obstacle):
    """逐项对应 MATLAB localDefaults；仅缺失/None 时填充默认值。"""
    o = _node(options)
    goal_bias = float(getattr(obstacle, "goalBias", 0.10))
    defaults = {
        "maxPlanningTime": getattr(obstacle, "maxPlanningTime", float("inf")),
        "randomSeed": getattr(obstacle, "randomSeed", 1),
        "storeTrees": False, "printSummary": False,
        "adaptivePartialExtension": True, "minimumPartialProgress": 0.0,
        "guideConfigurations": np.zeros((0, len(obstacle.qMin))),
        "startRetractionOffsets": np.zeros((0, len(obstacle.qMin))),
        "guideSampleRate": 0.20, "oppositeTreeSampleRate": 0.08,
        "repairSampleRate": 0.25, "informedSampleRate": 0.25,
        "informedCorridorRadius": 0.25,
        "localTreeSampleRate": 0.30, "localTreeSampleRadius": 0.08,
        "maximumGoalBias": min(0.25, max(goal_bias, 2.0 * goal_bias)),
        "repairRadius": 0.08, "repairQueueLimit": 32,
        "repairsPerFailure": 2, "useLowDiscrepancySampling": True,
        "adaptiveStepReduction": 0.65, "failurePenaltyDistance": 0.035,
        "maximumFailurePenaltyCount": 12,
        "solutionImprovementTime": 1.50,
        "goalPreferenceWeight": 0.10, "tcpPathCostWeight": 0.0,
        "directEdgeTimePerGoal": getattr(obstacle, "directEdgeTimePerGoal", 0.08),
        "maximumDirectGoalChecks": 4,
        "maximumConnectExtensionsPerSlice": 5,
        "maximumConnectTimePerSlice": 0.12,
    }
    for name, value in defaults.items():
        if not hasattr(o, name) or getattr(o, name) is None:
            setattr(o, name, value)
    if o.minimumPartialProgress <= 0:
        validation_step = float(getattr(obstacle, "validationStep", 0.03))
        o.minimumPartialProgress = (0.5 * validation_step
                                    if np.isfinite(validation_step) and validation_step > 0
                                    else 0.015)
    if not hasattr(o, "minimumAdaptiveStep") or o.minimumAdaptiveStep is None:
        o.minimumAdaptiveStep = max(2.0 * o.minimumPartialProgress,
                                    0.30 * float(getattr(obstacle, "stepSize", 0.08)))
    if not hasattr(o, "duplicateNodeTolerance") or o.duplicateNodeTolerance is None:
        o.duplicateNodeTolerance = max(1.0e-8, 0.25 * o.minimumPartialProgress)
    n = len(obstacle.qMin)
    if not hasattr(o, "lowDiscrepancyShift") or o.lowDiscrepancyShift is None:
        o.lowDiscrepancyShift = np.mod(
            (np.arange(1, n + 1) * 0.618033988749895)
            + float(o.randomSeed) * 0.414213562373095, 1.0)
    # MATLAB 中 [] 会变成 0×n；非空时必须保留顺序，不能通过 np.unique 排序。
    for field in ("guideConfigurations", "startRetractionOffsets"):
        arr = np.asarray(getattr(o, field), dtype=float)
        if arr.size == 0:
            arr = np.zeros((0, n), dtype=float)
        elif arr.ndim == 1 and arr.size == n:
            arr = arr.reshape(1, n)
        if arr.ndim != 2 or arr.shape[1] != n or not np.all(np.isfinite(arr)):
            raise ValueError("options.{} must be a finite M x {} matrix.".format(field, n))
        setattr(o, field, arr.copy())
    o.lowDiscrepancyShift = np.asarray(o.lowDiscrepancyShift, dtype=float).reshape(-1)
    return o

def _positive_integer(value, name):
    """不静默截断小数：MATLAB 对应要求 integer-valued numeric scalar。"""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("{} must be a positive integer.".format(name))
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("{} must be a positive integer.".format(name))
    if not np.isfinite(value) or value < 1 or value != math.floor(value):
        raise ValueError("{} must be a positive integer.".format(name))
    return int(value)


def _finite_scalar(value, name, lower=None, upper=None,
                   inclusive_lower=True, inclusive_upper=True, allow_inf=False):
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("{} must be a scalar number.".format(name))
    if np.isnan(x) or (not allow_inf and not np.isfinite(x)):
        raise ValueError("{} must be finite.".format(name))
    if lower is not None and (x < lower if inclusive_lower else x <= lower):
        raise ValueError("{} is below its permitted range.".format(name))
    if upper is not None and (x > upper if inclusive_upper else x >= upper):
        raise ValueError("{} exceeds its permitted range.".format(name))
    return x


def _binary_logical(value, name):
    """MATLAB normalizeBinaryLogical: logical scalar or numeric 0/1 only。"""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("{} must be boolean or numeric 0/1.".format(name))
    if not np.isfinite(v) or v not in (0.0, 1.0):
        raise ValueError("{} must be boolean or numeric 0/1.".format(name))
    return bool(v)


def _normalize(obstacle, n, options):
    """对应 MATLAB normalizeObstacle + validateDynamicDomainAndBridge。"""
    if not hasattr(obstacle, "qMin") or not hasattr(obstacle, "qMax"):
        raise ValueError("obstacle must contain qMin and qMax.")
    obstacle.qMin = np.asarray(obstacle.qMin, dtype=float).reshape(-1)
    obstacle.qMax = np.asarray(obstacle.qMax, dtype=float).reshape(-1)
    if obstacle.qMin.size != n or obstacle.qMax.size != n:
        raise ValueError("qMin/qMax dimensions do not match q_start.")
    if not np.all(np.isfinite(obstacle.qMin)) or not np.all(np.isfinite(obstacle.qMax)):
        raise ValueError("qMin/qMax must be finite.")
    if np.any(obstacle.qMax <= obstacle.qMin):
        raise ValueError("qMax must exceed qMin for all planning joints.")

    if not hasattr(obstacle, "weight") or obstacle.weight is None:
        obstacle.weight = (getattr(obstacle, "Weight")
                           if hasattr(obstacle, "Weight")
                           else 1.0 / (obstacle.qMax - obstacle.qMin) ** 2)
    obstacle.weight = np.asarray(obstacle.weight, dtype=float).reshape(-1)
    if (obstacle.weight.size != n or not np.all(np.isfinite(obstacle.weight))
            or np.any(obstacle.weight <= 0)):
        raise ValueError("obstacle.weight must have nq finite positive values.")
    if not hasattr(obstacle, "Weight"):
        obstacle.Weight = obstacle.weight.copy()  # 非 MATLAB 必需字段；便于 Python 下游复用。

    obstacle.stepSize = _finite_scalar(getattr(obstacle, "stepSize", 0.08),
                                       "obstacle.stepSize", lower=0, inclusive_lower=False)
    obstacle.goalBias = _finite_scalar(getattr(obstacle, "goalBias", 0.10),
                                       "obstacle.goalBias", lower=0, upper=1)
    obstacle.zeroDistanceTolerance = _finite_scalar(
        getattr(obstacle, "zeroDistanceTolerance", 1.0e-14),
        "obstacle.zeroDistanceTolerance", lower=0)
    # 与 MATLAB 一致：不要从另一个参数 zeroEdgeTolerance 推导这里的默认值。
    mjs = np.asarray(getattr(obstacle, "maxJointStep", np.deg2rad(2.0)),
                     dtype=float).reshape(-1)
    obstacle.maxJointStep = np.repeat(mjs, n) if mjs.size == 1 else mjs
    if (obstacle.maxJointStep.size != n
            or not np.all(np.isfinite(obstacle.maxJointStep))
            or np.any(obstacle.maxJointStep <= 0)):
        raise ValueError("obstacle.maxJointStep must have nq finite positive values.")
    obstacle.validationStep = _finite_scalar(
        getattr(obstacle, "validationStep", 0.03), "obstacle.validationStep",
        lower=0, inclusive_lower=False)
    obstacle.maxEdgeSamples = _positive_integer(
        getattr(obstacle, "maxEdgeSamples", 1000), "obstacle.maxEdgeSamples")
    obstacle.maxPlanningTime = _finite_scalar(
        options.maxPlanningTime, "options.maxPlanningTime", lower=0,
        inclusive_lower=False, allow_inf=True)
    obstacle.nq = n

    dynamic = _node(getattr(obstacle, "dynamicDomain", None))
    for name, default in (("enabled", False), ("radius", 0.28),
                          ("shrinkFactor", 0.82), ("minimumRadius", 0.08)):
        if not hasattr(dynamic, name) or getattr(dynamic, name) is None:
            setattr(dynamic, name, default)
    dynamic.enabled = _binary_logical(dynamic.enabled, "dynamicDomain.enabled")
    dynamic.radius = _finite_scalar(dynamic.radius, "dynamicDomain.radius", lower=0, inclusive_lower=False)
    dynamic.minimumRadius = _finite_scalar(dynamic.minimumRadius, "dynamicDomain.minimumRadius", lower=0, inclusive_lower=False, upper=dynamic.radius)
    dynamic.shrinkFactor = _finite_scalar(dynamic.shrinkFactor, "dynamicDomain.shrinkFactor", lower=0, upper=1, inclusive_lower=False, inclusive_upper=False)
    obstacle.dynamicDomain = dynamic

    bridge = _node(getattr(obstacle, "bridgeTest", None))
    for name, default in (("enabled", False), ("period", 20), ("radius", 0.10),
                          ("attempts", 1), ("failureCooldownThreshold", 24),
                          ("cooldownMultiplier", 4)):
        if not hasattr(bridge, name) or getattr(bridge, name) is None:
            setattr(bridge, name, default)
    bridge.enabled = _binary_logical(bridge.enabled, "bridgeTest.enabled")
    for name in ("period", "attempts", "failureCooldownThreshold", "cooldownMultiplier"):
        setattr(bridge, name, _positive_integer(getattr(bridge, name), "bridgeTest." + name))
    bridge.radius = _finite_scalar(bridge.radius, "bridgeTest.radius", lower=0, inclusive_lower=False)
    obstacle.bridgeTest = bridge

    for name in ("storeTrees", "printSummary", "adaptivePartialExtension", "useLowDiscrepancySampling"):
        value = getattr(options, name)
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError("options.{} must be boolean.".format(name))
    random_seed = _finite_scalar(options.randomSeed, "options.randomSeed", lower=0)
    if random_seed != math.floor(random_seed) or random_seed > 2 ** 32 - 1:
        raise ValueError("options.randomSeed must be a uint32-range integer.")
    options.randomSeed = int(random_seed)
    options.directEdgeTimePerGoal = _finite_scalar(options.directEdgeTimePerGoal,
                                                   "options.directEdgeTimePerGoal", lower=0, inclusive_lower=False)
    options.maximumConnectTimePerSlice = _finite_scalar(options.maximumConnectTimePerSlice,
                                                        "options.maximumConnectTimePerSlice", lower=0, inclusive_lower=False)
    for name in ("solutionImprovementTime", "goalPreferenceWeight", "tcpPathCostWeight"):
        setattr(options, name, _finite_scalar(getattr(options, name), "options." + name, lower=0))
    options.localTreeSampleRate = _finite_scalar(options.localTreeSampleRate,
                                                "options.localTreeSampleRate", lower=0, upper=1, inclusive_upper=False)
    options.localTreeSampleRadius = _finite_scalar(options.localTreeSampleRadius,
                                                  "options.localTreeSampleRadius", lower=0, inclusive_lower=False)
    options.informedCorridorRadius = _finite_scalar(options.informedCorridorRadius,
                                                   "options.informedCorridorRadius", lower=0, upper=1,
                                                   inclusive_lower=False)
    options.minimumPartialProgress = _finite_scalar(options.minimumPartialProgress,
                                                    "options.minimumPartialProgress", lower=0, inclusive_lower=False)
    options.maximumGoalBias = _finite_scalar(options.maximumGoalBias,
                                             "options.maximumGoalBias", lower=obstacle.goalBias, upper=1)
    if (options.lowDiscrepancyShift.size != n
            or not np.all(np.isfinite(options.lowDiscrepancyShift))):
        raise ValueError("options.lowDiscrepancyShift must contain nq finite values.")
    for name in ("repairRadius", "minimumAdaptiveStep", "failurePenaltyDistance", "duplicateNodeTolerance"):
        setattr(options, name, _finite_scalar(getattr(options, name), "options." + name,
                                              lower=0, inclusive_lower=False))
    if options.minimumAdaptiveStep > obstacle.stepSize:
        raise ValueError("minimumAdaptiveStep must not exceed obstacle.stepSize.")
    options.adaptiveStepReduction = _finite_scalar(options.adaptiveStepReduction,
                                                  "options.adaptiveStepReduction", lower=0, upper=1,
                                                  inclusive_lower=False, inclusive_upper=False)
    for name in ("repairQueueLimit", "repairsPerFailure", "maximumFailurePenaltyCount",
                 "maximumDirectGoalChecks", "maximumConnectExtensionsPerSlice"):
        setattr(options, name, _positive_integer(getattr(options, name), "options." + name))
    for name in ("guideSampleRate", "oppositeTreeSampleRate", "repairSampleRate", "informedSampleRate"):
        setattr(options, name, _finite_scalar(getattr(options, name), "options." + name, lower=0))
    guided_rate = (options.maximumGoalBias + options.guideSampleRate
                   + options.oppositeTreeSampleRate + options.repairSampleRate
                   + options.informedSampleRate)
    if guided_rate > 1.0:
        raise ValueError("Guided sampling probabilities exceed 1.")
    return obstacle

def _tree(roots,root_type,goal_indices):
    roots=np.asarray(roots,dtype=float); roots=roots.reshape(1,-1) if roots.ndim==1 else roots
    return ConfigNode.from_mapping({"V":roots.copy(),"parent":np.full(roots.shape[0],-1,dtype=int),"E":np.zeros((0,2),dtype=int),
        "rootType":root_type,"failureCount":np.zeros(roots.shape[0],dtype=int),"domainRadius":np.full(roots.shape[0],np.inf),
        "goalIndex":np.asarray(goal_indices,dtype=int).reshape(-1) if root_type=="goal" else np.zeros(roots.shape[0],dtype=int)})

def _add(tree,q,parent):
    idx=tree.V.shape[0]; tree.V=np.vstack([tree.V,np.asarray(q,dtype=float)]); tree.parent=np.append(tree.parent,int(parent)); tree.E=np.vstack([tree.E,[parent,idx]])
    tree.failureCount=np.append(tree.failureCount,0); tree.domainRadius=np.append(tree.domainRadius,np.inf); tree.goalIndex=np.append(tree.goalIndex,tree.goalIndex[parent]); return idx

def _trace(tree,index):
    ids=[int(index)]
    while tree.parent[ids[0]]!=-1:ids.insert(0,int(tree.parent[ids[0]]))
    return tree.V[ids,:]

def _nearest(tree,q,w,penalty,max_count,dynamic=True):
    diff=tree.V-q; ds=np.sum(diff*diff*w,axis=1); score=ds+np.minimum(tree.failureCount,max_count)*(penalty**2)
    if dynamic:
        eligible=np.logical_or(~np.isfinite(tree.domainRadius),np.sqrt(ds)<=tree.domainRadius)
        if not np.any(eligible):return -1
        score[~eligible]=np.inf
    return int(np.argmin(score))

def _edge(q0,q1,obstacle,start,max_time):
    q0=np.asarray(q0); q1=np.asarray(q1); delta=q1-q0
    detail=ConfigNode.from_mapping({"numberOfCheckedStates":0,"failedAlpha":float("nan"),"failedConfiguration":np.zeros(0),"stateDetail":None,
        "reason":"","lastValidAlpha":0.0,"lastValidConfiguration":np.zeros(0),"numberOfSegments":0})
    if np.max(np.abs(delta))<=obstacle.zeroDistanceTolerance:detail.reason="zero_length_edge";return True,detail,False
    joint=int(np.max(np.ceil(np.abs(delta)/obstacle.maxJointStep))); weighted=int(np.ceil(_dist(q0,q1,obstacle.weight)/obstacle.validationStep)); segments=max(1,joint,weighted); detail.numberOfSegments=segments
    if segments>obstacle.maxEdgeSamples:detail.reason="too_many_edge_samples";return False,detail,False
    if _clock()-start>=max_time:detail.reason="time_budget_exceeded";return False,detail,True
    valid,state_detail=_state(q1,obstacle); detail.numberOfCheckedStates+=1
    if not valid:detail.failedAlpha=1.0;detail.failedConfiguration=q1.copy();detail.stateDetail=state_detail;detail.reason=str(state_detail.reason);return False,detail,False
    for k in range(1,segments):
        if _clock()-start>=max_time:detail.reason="time_budget_exceeded";return False,detail,True
        alpha=float(k)/segments; q=q0+alpha*delta; valid,state_detail=_state(q,obstacle);detail.numberOfCheckedStates+=1
        if not valid:detail.failedAlpha=alpha;detail.failedConfiguration=q.copy();detail.stateDetail=state_detail;detail.reason=str(state_detail.reason);return False,detail,False
        detail.lastValidAlpha=alpha;detail.lastValidConfiguration=q.copy()
    detail.reason="free";detail.lastValidAlpha=1.0;detail.lastValidConfiguration=q1.copy();return True,detail,False

def _radical(index,base):
    value=0.0;factor=1.0/base;integer=int(index)
    while integer>0:value+=(integer%base)*factor;integer//=base;factor/=base
    return value

def _halton(index,n,shift):
    if n>len(_PRIMES):raise ValueError("low discrepancy dimension too large.")
    return np.mod(np.asarray([_radical(index,int(_PRIMES[i])) for i in range(n)])+np.asarray(shift).reshape(-1),1.0)

def _informed(qmin,qmax,qstart,qgoal,radius,shift,index):
    n=qmin.size;rng=qmax-qmin;us=(qstart-qmin)/rng;ug=(qgoal-qmin)/rng;extra=np.mod(np.sum(shift)+.381966011250105,1.0);p=_halton(index,n+1,np.r_[shift,extra]);alpha=p[0]
    direction=2*p[1:]-1;axis=ug-us;norm2=np.sum(axis*axis)
    if norm2>1e-14:direction=direction-np.dot(direction,axis)/norm2*axis
    dn=np.linalg.norm(direction)
    if dn<=1e-12:direction=np.zeros(n);direction[int(np.argmin(np.abs(axis)))]=1;dn=1
    direction/=dn;radial=p[-1]**(1.0/max(1,n-1));cross=np.sqrt(max(0.0,1-(2*alpha-1)**2));u=(1-alpha)*us+alpha*ug+radius*radial*cross*direction
    return qmin+np.clip(u,0,1)*rng

def _sample(tree,qmin,qmax,qstart,qgoal,opposite,guides,queue,goal_bias,o,rng,index):
    draw=rng.rand();gr=o.guideSampleRate if guides.size else 0;rr=o.repairSampleRate if queue else 0
    if draw<goal_bias:
        roots=np.where(opposite.parent==-1)[0];return opposite.V[int(rng.choice(roots))].copy(),"root_bias",queue
    if draw<goal_bias+gr:return guides[rng.randint(guides.shape[0])].copy(),"guide",queue
    if draw<goal_bias+gr+o.oppositeTreeSampleRate:return opposite.V[rng.randint(opposite.V.shape[0])].copy(),"opposite_tree",queue
    if queue and draw<goal_bias+gr+o.oppositeTreeSampleRate+rr:return queue.pop(),"boundary_repair",queue
    if draw<goal_bias+gr+o.oppositeTreeSampleRate+rr+o.informedSampleRate:return _informed(qmin,qmax,qstart,qgoal,o.informedCorridorRadius,o.lowDiscrepancyShift,index),"informed_corridor",queue
    if o.useLowDiscrepancySampling:return qmin+_halton(index,qmin.size,o.lowDiscrepancyShift)*(qmax-qmin),"low_discrepancy",queue
    return qmin+rng.rand(qmin.size)*(qmax-qmin),"uniform",queue

def _local(tree,qmin,qmax,radius,rng):
    idx=rng.randint(tree.V.shape[0]);direction=2*rng.rand(qmin.size)-1;dn=np.linalg.norm(direction)
    if dn<=1e-12:direction[0]=1;dn=1
    direction/=dn;radial=rng.rand()**(1.0/qmin.size);return np.clip(tree.V[idx]+radius*radial*direction*(qmax-qmin),qmin,qmax)

def _bridge(obstacle, start, max_time, index, shift):
    """对应 MATLAB sampleBridgeTestConfiguration；每次昂贵检测前检查预算。"""
    report = ConfigNode.from_mapping({"attempts": 0, "stateChecks": 0})
    n = int(obstacle.nq)
    joint_range = obstacle.qMax - obstacle.qMin
    for attempt in range(1, int(obstacle.bridgeTest.attempts) + 1):
        if _clock() - start >= max_time:
            return False, None, report, True
        report.attempts += 1
        base = _halton(index + attempt, n, shift)
        direction = 2.0 * _halton(index + 101 * attempt, n,
                                   np.mod(shift + 0.381966011250105, 1.0)) - 1.0
        direction_norm = np.linalg.norm(direction)
        if direction_norm <= 1.0e-12:
            continue
        direction /= direction_norm
        q_first = obstacle.qMin + base * joint_range
        q_second = obstacle.qMin + np.clip(
            base + obstacle.bridgeTest.radius * direction, 0.0, 1.0) * joint_range
        first_valid, _ = _state(q_first, obstacle)
        report.stateChecks += 1
        if first_valid:
            continue
        if _clock() - start >= max_time:
            return False, None, report, True
        second_valid, _ = _state(q_second, obstacle)
        report.stateChecks += 1
        if second_valid:
            continue
        q_middle = 0.5 * (q_first + q_second)
        if _clock() - start >= max_time:
            return False, None, report, True
        middle_valid, _ = _state(q_middle, obstacle)
        report.stateChecks += 1
        if middle_valid:
            return True, q_middle, report, False
    return False, None, report, False

def _partial(qfrom,detail,w,min_progress):
    q=getattr(detail,"lastValidConfiguration",np.zeros(0));
    if np.asarray(q).size and _dist(qfrom,q,w)>=min_progress:return True,np.asarray(q).copy()
    return False,None

def _adaptive(step,fail,o):return max(o.minimumAdaptiveStep,step*(o.adaptiveStepReduction**min(max(0,int(fail)),o.maximumFailurePenaltyCount)))
def _duplicate(tree,q,w,tol):return bool(np.any(np.sum((tree.V-q)**2*w,axis=1)<=tol*tol))
def _restrict(tree,idx,obs):
    if obs.dynamicDomain.enabled:tree.domainRadius[idx]=max(obs.dynamicDomain.minimumRadius,tree.domainRadius[idx]*obs.dynamicDomain.shrinkFactor) if np.isfinite(tree.domainRadius[idx]) else obs.dynamicDomain.radius

def _relax(tree,idx,obs):
    if obs.dynamicDomain.enabled and np.isfinite(tree.domainRadius[idx]):
        r=tree.domainRadius[idx]/obs.dynamicDomain.shrinkFactor;tree.domainRadius[idx]=np.inf if r>=obs.dynamicDomain.radius else r

def _repairs(queue,qfrom,detail,obs,o):
    qfrom=np.asarray(qfrom,dtype=float).reshape(-1)
    failed=np.asarray(getattr(detail,"failedConfiguration",np.zeros(0)),dtype=float).reshape(-1)
    if failed.size==0:return queue
    if failed.size!=qfrom.size:return queue
    last_valid=np.asarray(getattr(detail,"lastValidConfiguration",np.zeros(0)),dtype=float).reshape(-1)
    # When the first checked state of an edge is invalid, _edge has no
    # interior valid sample and intentionally leaves lastValidConfiguration
    # empty.  MATLAB's boundary-repair logic then uses qfrom, the known-valid
    # edge origin.  Do the same here instead of subtracting (nq,) and (0,).
    center=last_valid if last_valid.size==qfrom.size else qfrom.copy()
    jr=np.asarray(obs.qMax,dtype=float).reshape(-1)-np.asarray(obs.qMin,dtype=float).reshape(-1)
    if jr.size!=qfrom.size or np.any(jr<=0):return queue
    direction=(failed-center)/jr;dn=np.linalg.norm(direction)
    if dn<=obs.zeroDistanceTolerance:direction=(failed-qfrom)/jr;dn=np.linalg.norm(direction)
    if dn<=obs.zeroDistanceTolerance:return queue
    direction/=dn;unit=(center-obs.qMin)/jr;axes=np.argsort(np.abs(direction),kind="mergesort")
    for r in range(1,int(o.repairsPerFailure)+1):
        axis=axes[((r+1)//2-1)%axes.size];t=np.zeros_like(direction);t[axis]=1 if r%2 else -1;candidate=obs.qMin+np.clip(unit+o.repairRadius*t,0,1)*jr
        if _dist(center,candidate,obs.weight)<o.minimumPartialProgress:continue
        if queue and any(_dist(x,candidate,obs.weight)<=o.duplicateNodeTolerance for x in queue):continue
        queue.append(candidate)
    return queue[-int(o.repairQueueLimit):]

def _failure_counts():return ConfigNode.from_mapping({"selfCollision":0,"environmentCollision":0,"safetyDistanceViolation":0,"jointLimitViolation":0,"backendFailure":0,"other":0})
def _record(counts,detail):
    reason=str(getattr(detail,"reason",""));name={"self_collision":"selfCollision","environment_collision":"environmentCollision","safety_distance_violation":"safetyDistanceViolation","joint_limit_violation":"jointLimitViolation","collision_backend_failed":"backendFailure","collision_backend_exception":"backendFailure"}.get(reason,"other");setattr(counts,name,int(getattr(counts,name))+1)

def _tcp_path_penalty(path, obstacle):
    """对应 MATLAB tcpPathPenalty：完整机器人构型映射后计算左右 TCP 弧长。"""
    required = ("robot", "robotReferenceConfiguration", "planningToRobotIndices",
                "leftEEName", "rightEEName")
    if any(not hasattr(obstacle, name) for name in required) or path.shape[0] < 2:
        return 0.0, np.nan, np.nan, np.nan, np.nan

    reference = np.asarray(obstacle.robotReferenceConfiguration, dtype=float).reshape(-1)
    indices = np.asarray(obstacle.planningToRobotIndices, dtype=int).reshape(-1)
    if (indices.size != path.shape[1] or np.any(indices < 0)
            or np.any(indices >= reference.size)
            or np.unique(indices).size != indices.size):
        raise ValueError("planningToRobotIndices must be unique zero-based full-model indices.")
    if hasattr(obstacle.robot, "model") and reference.size != int(obstacle.robot.model.nq):
        raise ValueError("robotReferenceConfiguration must contain model.nq values.")

    left, right = [], []
    for q_planning in np.asarray(path, dtype=float):
        # MATLAB: qRobot(planningToRobotIndices) = path(stateIndex,:)
        q_robot = reference.copy()
        q_robot[indices] = q_planning
        t_left = obstacle.robot.world_frame_placement(
            q_robot, str(obstacle.leftEEName))
        t_right = obstacle.robot.world_frame_placement(
            q_robot, str(obstacle.rightEEName))
        left.append(_translation(t_left))
        right.append(_translation(t_right))
    left, right = np.asarray(left), np.asarray(right)
    left_arc = float(np.sum(np.linalg.norm(np.diff(left, axis=0), axis=1)))
    right_arc = float(np.sum(np.linalg.norm(np.diff(right, axis=0), axis=1)))
    left_chord = float(np.linalg.norm(left[-1] - left[0]))
    right_chord = float(np.linalg.norm(right[-1] - right[0]))
    left_ratio = left_arc / max(left_chord, 0.05)
    right_ratio = right_arc / max(right_chord, 0.05)
    penalty = (max(0.0, max(left_ratio, right_ratio) - 1.0)
               + 0.25 * max(0.0, left_ratio + right_ratio - 2.0))
    return penalty, left_arc, right_arc, left_ratio, right_ratio


def _translation(placement):
    if hasattr(placement, "translation"):
        return np.asarray(placement.translation, dtype=float).reshape(3)
    matrix = np.asarray(placement, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError("world_frame_placement must return an SE3 or 4x4 pose.")
    return matrix[:3, 3].copy()

def _final(info,g1,g2,path,status,obs,o,start,qs=None,qg=None):
    qs=[] if qs is None else qs;qg=[] if qg is None else qg;st,gt=(g1,g2) if g1.rootType=="start" else (g2,g1);info.searchTime=_clock()-start;info.startTreeNodes=st.V.shape[0];info.goalTreeNodes=gt.V.shape[0];info.totalTreeNodes=info.startTreeNodes+info.goalTreeNodes
    if info.startTreeNodes*info.goalTreeNodes<=40000:
        best=np.inf
        for q in st.V:best=min(best,float(np.min(np.sqrt(np.sum((gt.V-q)**2*obs.weight,axis=1)))))
        info.minimumTreeDistance=best;info.minimumTreeDistanceIsExact=True
    else:info.minimumTreeDistanceIsExact=False
    info.startTreeExtent=float(np.max(np.sqrt(np.sum((st.V-st.V[0])**2*obs.weight,axis=1))));info.goalTreeExtent=float(np.max(np.sqrt(np.sum((gt.V-gt.V[0])**2*obs.weight,axis=1))))
    info.repairQueueRemaining=len(qs)+len(qg);info.dynamicDomainRestrictedNodes=int(np.count_nonzero(np.isfinite(st.domainRadius))+np.count_nonzero(np.isfinite(gt.domainRadius)))
    info.pathNodeCount=path.shape[0] if status else 0;info.pathLength=float(np.sum(np.sqrt(np.sum(np.diff(path,axis=0)**2*obs.weight,axis=1)))) if status and path.shape[0]>1 else (0.0 if status else np.inf)
    if o.storeTrees:info.GStart=st;info.GGoal=gt
    return info

def _stable_unique_rows(values):
    """MATLAB unique(guides,'rows','stable')：保留第一个出现的构型。"""
    matrix = np.asarray(values, dtype=float)
    unique, seen = [], set()
    for row in matrix:
        key = tuple(row.tolist())
        if key not in seen:
            seen.add(key)
            unique.append(row.copy())
    return (np.asarray(unique, dtype=float).reshape((-1, matrix.shape[1]))
            if unique else np.zeros((0, matrix.shape[1]), dtype=float))


def _smaller_tree_first(first, second):
    return (second, first) if second.V.shape[0] < first.V.shape[0] else (first, second)


def _format_endpoint_failure(label, detail):
    message = "{}无效：{}".format(label, getattr(detail, "reason", "unknown"))
    for field, title in (("exceptionIdentifier", "异常标识"),
                         ("exceptionMessage", "底层信息")):
        value = getattr(detail, field, None)
        if value is not None and str(value):
            message += "；{}：{}".format(title, value)
    return message


def rrt_planning_budgeted(q_start,q_goal,obstacle,max_iterations,options=None):
    """MATLAB RRT_planning_budgeted 的 0-based Python 移植。

    两台 Elfin03 构成的双臂使用 nq=12，列顺序必须与 obstacle.qMin/
    planningToRobotIndices 一致。支持一个或多个 12 维 IK 目标根。
    返回 (status, P, info)；info.connectedGoalIndex 沿用 MATLAB 1-based。
    """
    q_start = np.asarray(q_start, dtype=float).reshape(-1)
    goals = np.asarray(q_goal, dtype=float)
    # MATLAB isvector(qGoal)：兼容 (n,), (1,n), (n,1)。
    if goals.ndim == 1 or (goals.ndim == 2 and 1 in goals.shape):
        goals = goals.reshape(1, -1)
    if goals.ndim!=2 or goals.shape[0]==0 or goals.shape[1]!=q_start.size:raise ValueError("q_goal must be non-empty M x nq.")
    max_iterations = _positive_integer(max_iterations, "max_iterations")
    o=_defaults(options,obstacle);obs=_normalize(obstacle,q_start.size,o);rng=np.random.RandomState(int(o.randomSeed));start=_clock();path=np.zeros((0,q_start.size));status=False
    info=ConfigNode.from_mapping({"iterations":0,"searchTime":0.0,"stateChecks":0,"edgeChecks":0,"directEdgeTimeouts":0,"pathNodeCount":0,"pathLength":np.inf,"failureReason":"","timedOut":False,
        "startTreeNodes":0,"goalTreeNodes":0,"totalTreeNodes":0,"GStart":None,"GGoal":None,"startDetail":None,"goalDetail":None,"goalDetails":[],"connectedGoalIndex":float("nan"),"connectedGoalCandidatePythonIndex":float("nan"),
        "numberOfGoalRoots":goals.shape[0],"lastEdgeDetail":None,"fullExtensionsAccepted":0,"partialExtensionsAccepted":0,"connectNodesAccepted":0,"connectSliceYields":0,"maximumConnectExtensionsObserved":0,
        "rootBiasSamples":0,"guideSamples":0,"oppositeTreeSamples":0,"uniformSamples":0,"validGuideCount":0,"ignoredGuideCount":0,"boundaryRepairSamples":0,"boundaryBridgeSamples":0,
        "trueBridgeAttempts":0,"trueBridgeSamples":0,"bridgeCooldownActivations":0,"bridgeEffectivePeriod":int(obs.bridgeTest.period),"dynamicDomainRejectedSamples":0,"dynamicDomainRestrictedNodes":0,
        "informedSamples":0,"localTreeSamples":0,"startRetractionNodes":0,"lowDiscrepancySamples":0,"adaptiveStepReductions":0,"duplicateNodesRejected":0,"minimumTreeDistance":np.inf,
        "minimumTreeDistanceIsExact":False,"startTreeExtent":0.0,"goalTreeExtent":0.0,"repairQueueRemaining":0,"edgeFailureCounts":_failure_counts(),
        "solutionCandidatesFound":0,"firstSolutionTime":np.nan,"bestSolutionCost":np.inf,
        "bestSolutionPathLength":np.inf,"bestSolutionGoalDistance":np.inf,
        "bestSolutionTCPPathPenalty":np.inf,"bestSolutionLeftTCPArc":np.nan,
        "bestSolutionRightTCPArc":np.nan,"bestSolutionLeftTCPDetourRatio":np.nan,
        "bestSolutionRightTCPDetourRatio":np.nan})
    sv,sd=_state(q_start,obs);info.stateChecks+=1;info.startDetail=sd
    if not sv:info.failureReason=_format_endpoint_failure("起点",sd);info.searchTime=_clock()-start;return False,path,info
    original=np.arange(goals.shape[0]);valid=[];details=[]
    for i,g in enumerate(goals):v,d=_state(g,obs);info.stateChecks+=1;details.append(d);valid.append(v)
    info.goalDetails=details;info.goalDetail=details[0]
    if not any(valid):info.failureReason=_format_endpoint_failure("全部终点",details[0]);info.searchTime=_clock()-start;return False,path,info
    mask=np.asarray(valid,dtype=bool);goals=goals[mask];original=original[mask];info.numberOfGoalRoots=goals.shape[0]
    goal_distance_from_start=np.sqrt(np.sum((goals-q_start)**2*obs.weight,axis=1))
    g1=_tree(q_start,"start",[0]);g2=_tree(goals,"goal",original+1);qs=[];qg=[];info.minimumTreeDistance=float(np.min(np.sqrt(np.sum((goals-q_start)**2*obs.weight,axis=1))));info.minimumTreeDistanceIsExact=True
    # start retraction chain
    for offset in o.startRetractionOffsets:
        if _clock()-start>=o.maxPlanningTime:info.failureReason="验证起点脱困链时超过RRT时间预算。";info.timedOut=True;return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
        cand=np.clip(q_start+offset,obs.qMin,obs.qMax);qfrom=g1.V[-1]
        if _dist(qfrom,cand,obs.weight)<=obs.zeroDistanceTolerance:continue
        free,detail,to=_edge(qfrom,cand,obs,start,o.maxPlanningTime);info.edgeChecks+=1;info.stateChecks+=detail.numberOfCheckedStates
        if to:
            info.failureReason="验证起点脱困链时超过RRT时间预算。";info.timedOut=True
            return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
        if not free:
            # Match MATLAB seedStartRetractionChain exactly: an invalid
            # optional experience edge ends the seed chain, but must not end
            # the RRT search.  The previous Python conversion returned here,
            # producing the observed empty failure reason after ~5 ms.
            break
        _add(g1,cand,g1.V.shape[0]-1);info.startRetractionNodes+=1
    # guides
    guides=[]
    for q in _stable_unique_rows(o.guideConfigurations) if o.guideConfigurations.size else []:
        if _clock()-start>=o.maxPlanningTime:info.failureReason="验证RRT引导构型时超过时间预算";info.timedOut=True;return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
        if _dist(q,q_start,obs.weight)<=obs.zeroDistanceTolerance or np.any([_dist(q,g,obs.weight)<=obs.zeroDistanceTolerance for g in goals]):info.ignoredGuideCount+=1;continue
        v,_=_state(q,obs);info.stateChecks+=1
        if v:guides.append(q)
        else:info.ignoredGuideCount+=1
    guides=np.asarray(guides,dtype=float).reshape((-1,q_start.size)) if guides else np.zeros((0,q_start.size));info.validGuideCount=guides.shape[0]
    direct=np.argsort(np.sqrt(np.sum((goals-q_start)**2*obs.weight,axis=1)),kind="mergesort")[:int(o.maximumDirectGoalChecks)]
    for gi in direct:
        deadline=min(o.maxPlanningTime,(_clock()-start)+o.directEdgeTimePerGoal);free,detail,to=_edge(q_start,goals[gi],obs,start,deadline);info.edgeChecks+=1;info.stateChecks+=detail.numberOfCheckedStates;info.lastEdgeDetail=detail
        if to:
            if _clock()-start>=o.maxPlanningTime:info.failureReason="多目标直接边检查期间超过RRT时间预算";info.timedOut=True;return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
            info.directEdgeTimeouts+=1;continue
        if free:
            path=np.vstack([q_start,goals[gi]]);status=True;info.connectedGoalCandidatePythonIndex=int(original[gi]);info.connectedGoalIndex=int(original[gi]+1);return True,path,_final(info,g1,g2,path,True,obs,o,start,qs,qg)
        _record(info.edgeFailureCounts,detail)
    bridge_fail=0;bridge_mult=1
    for iteration in range(1,int(max_iterations)+1):
        info.iterations=iteration
        elapsed=_clock()-start
        if status and elapsed>=float(info.firstSolutionTime)+float(o.solutionImprovementTime):break
        if elapsed>=o.maxPlanningTime:
            if not status:info.failureReason="超过RRT时间预算";info.timedOut=True
            break
        active=qs if g1.rootType=="start" else qg;opposite=qg if g1.rootType=="start" else qs
        progress=min(1,max(0,(_clock()-start)/max(o.maxPlanningTime,np.finfo(float).eps)));goal_bias=obs.goalBias+(o.maximumGoalBias-obs.goalBias)*np.sqrt(progress);goal=goals[(iteration-1)%goals.shape[0]]
        accepted=False;sample_type="";period=int(obs.bridgeTest.period)*bridge_mult;info.bridgeEffectivePeriod=period
        if obs.bridgeTest.enabled and iteration%period==0:
            accepted,qrand,br,to=_bridge(obs,start,o.maxPlanningTime,iteration,o.lowDiscrepancyShift);info.trueBridgeAttempts+=br.attempts;info.stateChecks+=br.stateChecks
            if to:
                if not status:info.failureReason="Bridge-test期间超过RRT时间预算";info.timedOut=True
                break
            if accepted:sample_type="true_bridge";info.trueBridgeSamples+=1;bridge_fail=0;bridge_mult=1
            else:
                bridge_fail+=br.attempts
                if bridge_fail>=obs.bridgeTest.failureCooldownThreshold and bridge_mult==1:bridge_mult=int(obs.bridgeTest.cooldownMultiplier);info.bridgeCooldownActivations+=1
        if not accepted and rng.rand()<o.localTreeSampleRate:qrand=_local(g1,obs.qMin,obs.qMax,o.localTreeSampleRadius,rng);sample_type="local_tree"
        elif not accepted:qrand,sample_type,active=_sample(g1,obs.qMin,obs.qMax,q_start,goal,g2,guides,active,goal_bias,o,rng,iteration)
        if g1.rootType=="start":qs=active
        else:qg=active
        # MATLAB switch sampleType：true_bridge 已在 bridge 阶段统计，不计入 uniform。
        if sample_type != "true_bridge":
            field = {"root_bias": "rootBiasSamples", "guide": "guideSamples",
                     "opposite_tree": "oppositeTreeSamples",
                     "boundary_repair": "boundaryRepairSamples",
                     "boundary_bridge": "boundaryBridgeSamples",
                     "informed_corridor": "informedSamples",
                     "local_tree": "localTreeSamples"}.get(sample_type, "uniformSamples")
            setattr(info, field, int(getattr(info, field)) + 1)
        if sample_type == "low_discrepancy":
            info.lowDiscrepancySamples += 1
        ni=_nearest(g1,qrand,obs.weight,o.failurePenaltyDistance,o.maximumFailurePenaltyCount,True)
        if ni<0:info.dynamicDomainRejectedSamples+=1;g1,g2=_smaller_tree_first(g1,g2);continue
        qnearest=g1.V[ni];local_step=_adaptive(obs.stepSize,g1.failureCount[ni],o)
        if local_step<obs.stepSize:info.adaptiveStepReductions+=1
        d=_dist(qnearest,qrand,obs.weight);qnew=qrand.copy() if d<=local_step else qnearest+(local_step/d)*(qrand-qnearest)
        if _dist(qnearest,qnew,obs.weight)<=obs.zeroDistanceTolerance:
            g1,g2=_smaller_tree_first(g1,g2)
            continue
        free,detail,to=_edge(qnearest,qnew,obs,start,o.maxPlanningTime);info.edgeChecks+=1;info.stateChecks+=detail.numberOfCheckedStates;info.lastEdgeDetail=detail
        if to:
            if not status:info.failureReason="扩展第一棵树时超过RRT时间预算";info.timedOut=True
            break
        partial=False
        if not free:
            g1.failureCount[ni]+=1;_restrict(g1,ni,obs);_record(info.edgeFailureCounts,detail)
            if g1.rootType=="start":qs=_repairs(qs,qnearest,detail,obs,o)
            else:qg=_repairs(qg,qnearest,detail,obs,o)
        else:g1.failureCount[ni]=max(0,g1.failureCount[ni]-1);_relax(g1,ni,obs)
        if not free and o.adaptivePartialExtension:partial,qnew=_partial(qnearest,detail,obs.weight,o.minimumPartialProgress)
        if not free and not partial:
            g1,g2=_smaller_tree_first(g1,g2)
            continue
        if _duplicate(g1,qnew,obs.weight,o.duplicateNodeTolerance):
            info.duplicateNodesRejected+=1
            g1,g2=_smaller_tree_first(g1,g2)
            continue
        new1=_add(g1,qnew,ni);info.partialExtensionsAccepted+=int(partial);info.fullExtensionsAccepted+=int(not partial)
        ni2=_nearest(g2,qnew,obs.weight,o.failurePenaltyDistance,o.maximumFailurePenaltyCount,False);qcur=g2.V[ni2].copy();conn=ni2;info.minimumTreeDistance=min(info.minimumTreeDistance,_dist(qcur,qnew,obs.weight));reached=_dist(qcur,qnew,obs.weight)<=obs.zeroDistanceTolerance;slice_start=_clock();extensions=0
        while not reached:
            if _clock()-start>=o.maxPlanningTime:
                if not status:info.failureReason="贪婪Connect阶段超过RRT时间预算";info.timedOut=True
                break
            if extensions>=o.maximumConnectExtensionsPerSlice or _clock()-slice_start>=o.maximumConnectTimePerSlice:info.connectSliceYields+=1;break
            step=_adaptive(obs.stepSize,g2.failureCount[conn],o);d=_dist(qcur,qnew,obs.weight);qnext=qnew.copy() if d<=step else qcur+(step/d)*(qnew-qcur)
            if _dist(qcur,qnext,obs.weight)<=obs.zeroDistanceTolerance:break
            cf,cd,to=_edge(qcur,qnext,obs,start,o.maxPlanningTime);info.edgeChecks+=1;info.stateChecks+=cd.numberOfCheckedStates;info.lastEdgeDetail=cd
            if to:
                if not status:info.failureReason="贪婪Connect边检查期间超过RRT时间预算";info.timedOut=True
                break
            if not cf:
                g2.failureCount[conn]+=1;_restrict(g2,conn,obs);_record(info.edgeFailureCounts,cd)
                if g2.rootType=="start":qs=_repairs(qs,qcur,cd,obs,o)
                else:qg=_repairs(qg,qcur,cd,obs,o)
                pc,qp=_partial(qcur,cd,obs.weight,o.minimumPartialProgress) if o.adaptivePartialExtension else (False,None)
                if pc:
                    if _duplicate(g2,qp,obs.weight,o.duplicateNodeTolerance):
                        info.duplicateNodesRejected+=1
                    else:
                        conn=_add(g2,qp,conn);info.partialExtensionsAccepted+=1;info.connectNodesAccepted+=1;qcur=qp
                break
            g2.failureCount[conn]=max(0,g2.failureCount[conn]-1);_relax(g2,conn,obs)
            if _duplicate(g2,qnext,obs.weight,o.duplicateNodeTolerance):info.duplicateNodesRejected+=1;break
            conn=_add(g2,qnext,conn);info.fullExtensionsAccepted+=1;info.connectNodesAccepted+=1;extensions+=1;info.maximumConnectExtensionsObserved=max(info.maximumConnectExtensionsObserved,extensions);qcur=qnext;info.minimumTreeDistance=min(info.minimumTreeDistance,_dist(qcur,qnew,obs.weight));reached=_dist(qcur,qnew,obs.weight)<=obs.zeroDistanceTolerance
        if info.timedOut:break
        if reached:
            p1=_trace(g1,new1);p2=_trace(g2,conn)
            if g1.rootType=="start":candidate_path=np.vstack([p1,np.flipud(p2[:-1])]);goal_index=int(g2.goalIndex[conn])
            else:candidate_path=np.vstack([p2,np.flipud(p1[:-1])]);goal_index=int(g1.goalIndex[new1])
            candidate_length=float(np.sum(np.sqrt(np.sum(np.diff(candidate_path,axis=0)**2*obs.weight,axis=1))))
            matches=np.where(original==goal_index-1)[0]
            local_goal_index=int(matches[0]) if matches.size else 0
            candidate_goal_distance=float(goal_distance_from_start[local_goal_index])
            tcp_penalty,left_arc,right_arc,left_ratio,right_ratio=_tcp_path_penalty(candidate_path,obs)
            candidate_cost=(candidate_length+float(o.goalPreferenceWeight)*candidate_goal_distance+
                float(o.tcpPathCostWeight)*tcp_penalty)
            info.solutionCandidatesFound+=1
            if not status or candidate_cost<float(info.bestSolutionCost)-1e-12:
                path=candidate_path;info.connectedGoalIndex=goal_index;info.connectedGoalCandidatePythonIndex=goal_index-1
                info.bestSolutionCost=candidate_cost;info.bestSolutionPathLength=candidate_length
                info.bestSolutionGoalDistance=candidate_goal_distance;info.bestSolutionTCPPathPenalty=tcp_penalty
                info.bestSolutionLeftTCPArc=left_arc;info.bestSolutionRightTCPArc=right_arc
                info.bestSolutionLeftTCPDetourRatio=left_ratio;info.bestSolutionRightTCPDetourRatio=right_ratio
            if not status:status=True;info.firstSolutionTime=_clock()-start
            info.failureReason=""
        g1,g2=_smaller_tree_first(g1,g2)
    if not status and not info.failureReason:info.failureReason="达到最大迭代次数，仍未找到候选路径"
    info=_final(info,g1,g2,path,status,obs,o,start,qs,qg)
    if o.printSummary:print("RRT-Connect：成功={}，迭代={}，状态检查={}，耗时={:.3f} s".format(int(status),info.iterations,info.stateChecks,info.searchTime))
    return status,path,info

RRT_planning_budgeted = rrt_planning_budgeted
