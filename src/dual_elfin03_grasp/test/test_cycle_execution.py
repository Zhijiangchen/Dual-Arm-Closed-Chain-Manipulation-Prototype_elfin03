"""Exercise real cycle methods with a deterministic ROS clock/message adapter."""
import ast
import json
import os
import sys
import types
import unittest
import numpy as np


class Clock:
    current = 0.
    def __init__(self, value=0): self.value = value
    def to_sec(self): return self.value
    def __sub__(self, other): return Clock(self.value-other.value)
    @staticmethod
    def now(): return Clock(Clock.current)


class Response:
    def __init__(self, success, message): self.success, self.message = success, message


class Namespace(object):
    def __init__(self, **kwargs): self.__dict__.update(kwargs)


def load_module():
    rospy = types.ModuleType('rospy')
    rospy.Time = Clock; rospy.Service = lambda *a: None; rospy.logerr = lambda *a: None
    messages = types.ModuleType('std_msgs.msg'); messages.Int8 = messages.Bool = lambda **kw: kw
    srv = types.ModuleType('dual_elfin03_msgs.srv'); srv.CycleCommand = object; srv.CycleCommandResponse = Response
    std_srv = types.ModuleType('std_srvs.srv'); std_srv.TriggerResponse = Response
    path = os.path.join(os.path.dirname(__file__), '..', 'src', 'dual_elfin03_grasp', 'cycle_execution.py')
    replacements = {'rospy': rospy, 'std_msgs.msg': messages,
                    'std_srvs.srv': std_srv, 'dual_elfin03_msgs.srv': srv}
    old = dict((k, sys.modules.get(k)) for k in replacements)
    sys.modules.update(replacements)
    try:
        module = types.ModuleType('tested_cycle')
        with open(path, 'rb') as stream: source = stream.read()
        eval(compile(source, path, 'exec'), module.__dict__)
    finally:
        for key, value in old.items():
            if value is None: sys.modules.pop(key, None)
            else: sys.modules[key] = value
    return module


class CycleTest(unittest.TestCase):
    def setUp(self):
        self.module = load_module(); Clock.current = 0
        self.c = self.module.CycleExecution(); c = self.c
        c.init_cycle_execution(); c.active = True; c.auto_start = False
        c.transport_finished = False; c.transport_p = {'loop': False}
        c.transport_pose_errors = (0., 0.)
        c.p = {'ros': {'feedback_timeout': .5}, 'initial_position_tolerance': .02,
               'absolute_pose_tolerance': .003, 'relative_pose_tolerance': .005,
               'execution_timing': {'hardware_joint_velocity_limits': [1]*12, 'hardware_velocity_scale': .1}}
        c.sensor = {'message_timeout': .5}
        c.require_streaming_ready = True; c.streaming_ready = True
        c.cfg = Namespace(jointNames=['j'+str(i) for i in range(12)],
                                     qMin=np.full(12, -3.), qMax=np.full(12, 3.), qddSoftMax=np.ones(12)*2)
        c.ft_mode_pub = c.pregrasp_active_pub = Namespace(publish=lambda m: None)
        self.q = np.zeros(12); self.dq = np.zeros(12); self.stale = False
        c._snapshot = lambda: (self.q, self.dq, Clock(-10 if self.stale else Clock.current),
            np.zeros(6), Clock.now(), np.zeros(6), Clock.now(), True, True, True, True)
        c._publish_reference = lambda *a: None

    def command(self, name, traj=None):
        return self.c.cycle_command(Namespace(command=name, trajectory=traj, secondary=traj))

    def trajectory(self):
        return Namespace(joint_names=self.c.cfg.jointNames, points=[
            Namespace(time_from_start=Clock(t), positions=[q]*12,
                                  velocities=[0.]*12, accelerations=[0.]*12)
            for t, q in [(0, 0), (1, .1)]])

    def test_transport_snapshot_requires_settled_valid_fresh_baseline(self):
        self.c.transport_baseline = Namespace(valid=False, object_left=np.eye(4),
            object_right=np.eye(4), delta=.01)
        self.c.delta = .02
        self.assertFalse(self.command('transport_snapshot').success)
        self.c.transport_finished = True
        self.assertFalse(self.command('transport_snapshot').success)
        self.c.transport_baseline.valid = True
        self.stale = True
        self.assertFalse(self.command('transport_snapshot').success)
        self.stale = False; self.dq[:] = .1
        self.assertFalse(self.command('transport_snapshot').success)
        self.dq[:] = 0
        result = self.command('transport_snapshot')
        self.assertTrue(result.success, result.message)
        data = json.loads(result.message)
        self.assertEqual(data['joint_names'], self.c.cfg.jointNames)
        self.assertEqual(data['positions'], self.q.tolist())
        self.assertEqual(data['delta_initial'], .01)
        self.assertEqual(data['delta'], .02)
        self.assertIsNone(self.c.post_phase)

    def test_release_requires_non_looping_finished_settled_transport(self):
        self.assertFalse(self.command('release').success)
        self.c.transport_finished = True; self.c.transport_p['loop'] = True
        self.assertFalse(self.command('release').success)
        self.c.transport_p['loop'] = False; self.dq[:] = .1
        self.assertFalse(self.command('release').success)
        self.dq[:] = 0
        self.assertTrue(self.command('release').success)
        self.assertEqual(self.c.post_phase, 'hold')

    def test_execution_requires_physical_arrival_before_completion(self):
        self.c.transport_finished = True; self.command('release')
        self.assertTrue(self.command('execute', self.trajectory()).success)
        Clock.current = 2; self.c.cycle_tick()
        self.assertEqual(self.c.post_phase, 'executing')
        self.q[:] = .1; self.c.cycle_tick()
        self.assertEqual(self.c.post_phase, 'hold')

    def test_stale_feedback_and_lost_stream_stop_cycle(self):
        self.c.transport_finished = True; self.command('release')
        self.stale = True; self.c.cycle_tick()
        self.assertFalse(self.c.active)
        self.assertFalse(self.command('status').success)

    def test_invalid_start_and_failed_reload_never_restart(self):
        self.c.transport_finished = True; self.command('release')
        self.q[:] = .5
        self.assertFalse(self.command('execute', self.trajectory()).success)
        def fail(messages): raise ValueError('bad join')
        self.c._load_and_assemble_reference = fail
        self.assertFalse(self.command('reload', self.trajectory()).success)
        self.assertFalse(self.c.active)
