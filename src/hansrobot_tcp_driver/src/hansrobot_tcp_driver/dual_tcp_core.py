from __future__ import absolute_import, division, print_function

import math
import threading


def finite_difference_velocity(previous, current, sample_period):
    """Estimate joint velocity from one position RPC per feedback sample."""
    current = [float(value) for value in current]
    previous = _finite_vector(previous, len(current), "previous position")
    sample_period = float(sample_period)
    if sample_period <= 0.0:
        raise ValueError("sample_period must be positive")
    return [(new-old)/sample_period for old, new in zip(previous, current)]


def run_parallel_pair(left_call, right_call):
    """Run independent left/right controller calls concurrently.

    Each arm owns a separate TCP connection and lock.  Pairing their blocking
    SDK calls prevents one arm's network round trip from consuming the other
    arm's 20 ms ServoJ cycle budget.
    """
    calls = (left_call, right_call)
    results = [None, None]
    errors = [None, None]

    def worker(index):
        try:
            results[index] = calls[index]()
        except BaseException as error:  # Preserve SDK and ROS exceptions.
            errors[index] = error

    threads = [threading.Thread(target=worker, args=(index,))
               for index in range(2)]
    for thread in threads:
        thread.daemon = True
        thread.start()
    for thread in threads:
        thread.join()
    for error in errors:
        if error is not None:
            raise error
    return results[0], results[1]


def _finite_vector(values, size, label):
    result = [float(value) for value in values]
    if len(result) != int(size):
        raise ValueError("{} must contain {} values".format(label, size))
    if any(math.isnan(value) or math.isinf(value) for value in result):
        raise ValueError("{} must contain only finite values".format(label))
    return result


def command_in_joint_order(source_names, source_values, required_names):
    names = [str(name) for name in source_names]
    required = [str(name) for name in required_names]
    values = _finite_vector(source_values, len(names), "source_values")
    if len(set(names)) != len(names):
        raise ValueError("source joint names must be unique")
    if len(set(required)) != len(required):
        raise ValueError("required joint names must be unique")
    if set(names) != set(required):
        missing = sorted(set(required) - set(names))
        extra = sorted(set(names) - set(required))
        raise ValueError("joint contract mismatch: missing={} extra={}".format(
            missing, extra))
    by_name = dict(zip(names, values))
    return [by_name[name] for name in required]


def split_dual_arm(values):
    result = _finite_vector(values, 12, "dual-arm vector")
    return result[:6], result[6:]


def limit_position_step(previous, target, velocity_limits, period,
                        velocity_scale):
    previous = [float(value) for value in previous]
    target = _finite_vector(target, len(previous), "target")
    limits = _finite_vector(velocity_limits, len(previous), "velocity_limits")
    period = float(period)
    velocity_scale = float(velocity_scale)
    if period <= 0.0 or velocity_scale <= 0.0 or velocity_scale > 1.0:
        raise ValueError("period must be positive and velocity_scale in (0, 1]")
    if any(limit <= 0.0 for limit in limits):
        raise ValueError("velocity limits must be positive")
    output = []
    for old, requested, limit in zip(previous, target, limits):
        maximum_step = limit * velocity_scale * period
        delta = max(-maximum_step, min(maximum_step, requested - old))
        output.append(old + delta)
    return output


def retime_trajectory_to_velocity_limits(points, velocity_limits,
                                         velocity_scale):
    """Uniformly stretch a trajectory to the physical output velocity.

    Uniform scaling preserves the MATLAB path, relative timing between both
    arms, and all asynchronous-arrival timing.  Position samples are unchanged;
    time is multiplied and analytic velocity is divided by the same factor.
    """
    converted = []
    for time_from_start, q, dq in points:
        converted.append((
            float(time_from_start),
            _finite_vector(q, len(velocity_limits), "trajectory position"),
            _finite_vector(dq, len(velocity_limits), "trajectory velocity"),
        ))
    if not converted:
        raise ValueError("trajectory must contain at least one point")
    limits = _finite_vector(
        velocity_limits, len(converted[0][1]), "velocity_limits")
    velocity_scale = float(velocity_scale)
    if velocity_scale <= 0.0 or velocity_scale > 1.0:
        raise ValueError("velocity_scale must be in (0, 1]")
    effective_limits = [value * velocity_scale for value in limits]
    if any(value <= 0.0 for value in effective_limits):
        raise ValueError("effective velocity limits must be positive")

    factor = 1.0
    previous_time = -1.0
    for index, point in enumerate(converted):
        if point[0] < 0.0 or point[0] <= previous_time:
            raise ValueError("trajectory times must be strictly increasing")
        if index:
            dt = point[0] - converted[index - 1][0]
            for current, previous, limit in zip(
                    point[1], converted[index - 1][1], effective_limits):
                factor = max(factor, abs(current - previous) / (dt * limit))
        previous_time = point[0]

    retimed = [
        (time_from_start * factor, list(q),
         [value / factor for value in dq])
        for time_from_start, q, dq in converted
    ]
    return retimed, float(factor)


def maximum_joint_error(actual, reference):
    actual = [float(value) for value in actual]
    reference = _finite_vector(reference, len(actual), "reference")
    if not actual:
        raise ValueError("joint vectors must not be empty")
    errors = [abs(a - b) for a, b in zip(actual, reference)]
    index = max(range(len(errors)), key=lambda item: errors[item])
    return errors[index], index


class DelayedCommandHistory(object):
    """Command history used to compensate the controller lookahead delay."""

    def __init__(self, joint_count):
        self.joint_count = int(joint_count)
        self.samples = []

    def reset(self, stamp, q):
        self.samples = [(float(stamp), _finite_vector(
            q, self.joint_count, "command history position"))]

    def append(self, stamp, q):
        stamp = float(stamp)
        q = _finite_vector(q, self.joint_count, "command history position")
        if self.samples and stamp <= self.samples[-1][0]:
            raise ValueError("command history stamps must increase")
        self.samples.append((stamp, q))

    def reference(self, now, delay):
        if not self.samples:
            raise ValueError("command history is empty")
        target = float(now) - max(0.0, float(delay))
        if target <= self.samples[0][0]:
            return list(self.samples[0][1])
        for left, right in zip(self.samples[:-1], self.samples[1:]):
            if target <= right[0]:
                alpha = ((target - left[0]) /
                         max(right[0] - left[0], 1.0e-12))
                return [(1.0 - alpha) * a + alpha * b
                        for a, b in zip(left[1], right[1])]
        return list(self.samples[-1][1])

    def trim(self, now, delay, margin=0.2):
        keep_after = float(now) - max(0.0, float(delay)) - float(margin)
        while len(self.samples) > 2 and self.samples[1][0] < keep_after:
            del self.samples[0]


class DualArmCommandBuffer(object):
    """Pure command arbitration shared by the ROS/TCP boundary and tests."""

    def __init__(self, joint_count):
        self.joint_count = int(joint_count)
        self.trajectory = None
        self.trajectory_start = None
        self.streaming_q = None
        self.streaming_dq = None
        self.streaming_stamp = None

    def set_trajectory(self, points, start_time):
        converted = []
        previous_time = -1.0
        for time_from_start, q, dq in points:
            time_from_start = float(time_from_start)
            if time_from_start < 0.0 or time_from_start <= previous_time:
                raise ValueError("trajectory times must be strictly increasing")
            converted.append((
                time_from_start,
                _finite_vector(q, self.joint_count, "trajectory position"),
                _finite_vector(dq, self.joint_count, "trajectory velocity")))
            previous_time = time_from_start
        if not converted:
            raise ValueError("trajectory must contain at least one point")
        self.trajectory = converted
        self.trajectory_start = float(start_time)
        self.streaming_q = None
        self.streaming_dq = None
        self.streaming_stamp = None

    def set_streaming(self, q, dq, stamp):
        self.streaming_q = _finite_vector(
            q, self.joint_count, "streaming position")
        self.streaming_dq = _finite_vector(
            dq, self.joint_count, "streaming velocity")
        self.streaming_stamp = float(stamp)
        self.trajectory = None
        self.trajectory_start = None

    def sample(self, now):
        if self.trajectory is None:
            raise ValueError("no active trajectory")
        elapsed = max(0.0, float(now) - self.trajectory_start)
        if elapsed <= self.trajectory[0][0]:
            return (list(self.trajectory[0][1]),
                    list(self.trajectory[0][2]), False)
        for left, right in zip(self.trajectory[:-1], self.trajectory[1:]):
            if elapsed <= right[0]:
                denominator = max(right[0] - left[0], 1.0e-12)
                alpha = (elapsed - left[0]) / denominator
                q = [(1.0 - alpha) * a + alpha * b
                     for a, b in zip(left[1], right[1])]
                dq = [(1.0 - alpha) * a + alpha * b
                      for a, b in zip(left[2], right[2])]
                return q, dq, False
        return (list(self.trajectory[-1][1]),
                list(self.trajectory[-1][2]), True)

    def command(self, now, streaming_timeout, measured_q):
        now = float(now)
        if (self.streaming_stamp is not None
                and now - self.streaming_stamp <= float(streaming_timeout)):
            return (list(self.streaming_q), list(self.streaming_dq),
                    "streaming")
        if self.trajectory is not None:
            q, dq, complete = self.sample(now)
            if complete:
                return q, dq, "trajectory_hold"
            return q, dq, "trajectory"
        measured = _finite_vector(
            measured_q, self.joint_count, "measured position")
        return measured, [0.0] * self.joint_count, "hold"
