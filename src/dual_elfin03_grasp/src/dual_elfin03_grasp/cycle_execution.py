"""Post-transport reference execution inside the existing streaming owner."""
import threading
import json
import numpy as np
import rospy
from std_msgs.msg import Int8, Bool
from std_srvs.srv import TriggerResponse
from dual_elfin03_msgs.srv import CycleCommand, CycleCommandResponse
from dual_elfin03_grasp.stage12_reference import (
    joint_trajectory_to_reference, retime_reference_to_velocity_limits)
from dual_elfin03_trajectory_control.computed_torque import interpolate_reference


class CycleExecution(object):
    def init_cycle_execution(self):
        self.execution_lock = threading.RLock()
        self.post_phase = None
        self.post_reference = None
        self.post_fault = ''
        rospy.Service('/dual_elfin03_cycle/command', CycleCommand, self.cycle_command)

    def _locked_timer(self, event):
        with self.execution_lock:
            self._timer(event)

    def transport_settled(self, snapshot):
        return (snapshot is not None and np.max(np.abs(snapshot[1])) < .01 and
                self.transport_pose_errors[0] <= self.p['absolute_pose_tolerance'] and
                self.transport_pose_errors[1] <= self.p['relative_pose_tolerance'])

    def _locked_start(self, request):
        with self.execution_lock:
            if self.post_phase or self.post_fault:
                return TriggerResponse(False, 'cycle owns post-motion state; restart launch after stopping')
            return self._start_service(request)

    def _locked_stop(self, request):
        with self.execution_lock:
            self.auto_start = False
            if self.post_phase: self.post_fault = 'operator stopped cycle'
            return self._stop_service(request)

    def cycle_command(self, request):
        with self.execution_lock:
            try:
                if request.command == 'status':
                    if self.post_fault: return CycleCommandResponse(False, self.post_fault)
                    if not self.active: return CycleCommandResponse(False, 'controller inactive')
                    if self.post_phase: return CycleCommandResponse(True, self.post_phase)
                    snap = self._snapshot()
                    settled = self.transport_settled(snap)
                    return CycleCommandResponse(True, 'transport_complete' if self.transport_finished and settled else 'grasp_transport')
                if request.command == 'stop':
                    self.active = False; self.auto_start = False
                    self.post_fault = 'cycle stopped'
                    return CycleCommandResponse(True, 'stopped')
                if not self.active:
                    raise ValueError('controller inactive')
                snapshot = self._snapshot()
                if snapshot is None or (rospy.Time.now()-snapshot[2]).to_sec() > float(self.p['ros']['feedback_timeout']):
                    raise ValueError('joint feedback unavailable/stale')
                q = snapshot[0]
                if request.command == 'transport_snapshot':
                    baseline = self.transport_baseline
                    if (self.post_phase or not self.transport_finished or
                            self.transport_p.get('loop', False) or not baseline.valid or
                            not self.transport_settled(snapshot)):
                        raise ValueError('snapshot requires settled transport and valid measured grasp baseline')
                    # Same lock as the controller timer: joints, compliance and
                    # the captured grasp transform belong to one observation.
                    return CycleCommandResponse(True, json.dumps(dict(
                        joint_names=list(self.cfg.jointNames), positions=q.tolist(),
                        object_left=baseline.object_left.tolist(),
                        object_right=baseline.object_right.tolist(),
                        delta=float(self.delta), delta_initial=float(baseline.delta))))
                if request.command == 'release':
                    if self.post_phase or not self.transport_finished or self.transport_p.get('loop', False):
                        raise ValueError('release requires completed non-looping transport')
                    if not self.transport_settled(snapshot):
                        raise ValueError('transport has not physically settled')
                    self.post_phase = 'hold'; self.post_hold = q.copy()
                    self.ft_mode_pub.publish(Int8(data=-1))
                elif request.command == 'execute':
                    if self.post_phase != 'hold': raise ValueError('execute requires hold')
                    ref = joint_trajectory_to_reference(request.trajectory, self.cfg.jointNames)
                    if np.max(np.abs(ref[1][0]-q)) > self.p['initial_position_tolerance']:
                        raise ValueError('post trajectory start mismatch')
                    if np.any(ref[1] < self.cfg.qMin) or np.any(ref[1] > self.cfg.qMax):
                        raise ValueError('post trajectory violates joint limits')
                    if any(np.max(np.abs(a[[0, -1]])) > 1e-6 for a in ref[2:]):
                        raise ValueError('post trajectory must start/end at rest')
                    timing = self.p['execution_timing']
                    ref, _ = retime_reference_to_velocity_limits(ref,
                        timing['hardware_joint_velocity_limits'], timing['hardware_velocity_scale'], 'cycle')
                    if np.any(np.abs(ref[3]) > np.asarray(self.cfg.qddSoftMax)+1e-6):
                        raise ValueError('post trajectory violates acceleration limits')
                    self.post_reference = ref; self.post_start = rospy.Time.now()
                    self.post_phase = 'executing'
                elif request.command == 'reload':
                    if self.post_phase != 'hold': raise ValueError('reload requires hold')
                    # Timer and service serialize ownership, including runtime reset.
                    self._load_and_assemble_reference((request.trajectory, request.secondary))
                    self._build_blocks()
                    self.post_phase = None
                    result = self._start_service(None)
                    if not result.success: raise ValueError(result.message)
                    self.last_control_cycle_stamp = None
                    self.consecutive_control_overruns = 0
                else:
                    raise ValueError('Unknown cycle command')
                return CycleCommandResponse(True, self.post_phase or 'grasp_transport')
            except Exception as exc:
                # Invalid commands never leave a partially reloaded controller running.
                if request.command == 'reload':
                    self.active = False; self.post_fault = str(exc)
                return CycleCommandResponse(False, str(exc))

    def cycle_tick(self):
        try:
            snap = self._snapshot()
            if snap is None: raise ValueError('feedback disappeared')
            now = rospy.Time.now()
            if (now-snap[2]).to_sec() > float(self.p['ros']['feedback_timeout']):
                raise ValueError('post-motion joint feedback timeout')
            if self.require_streaming_ready and not self.streaming_ready:
                raise ValueError('streaming readiness lost')
            if any((now-s).to_sec() > float(self.sensor['message_timeout']) for s in (snap[4], snap[6])):
                raise ValueError('post-motion force feedback timeout')
            self.ft_mode_pub.publish(Int8(data=-1))
            self.pregrasp_active_pub.publish(Bool(data=False))
            if self.post_phase == 'hold':
                q, dq, ddq = self.post_hold, np.zeros(12), np.zeros(12)
            else:
                elapsed = (now-self.post_start).to_sec()
                ref = self.post_reference
                q, dq, ddq = interpolate_reference(*(ref+(elapsed,)))
                if elapsed >= ref[0][-1]:
                    if np.max(np.abs(snap[0]-ref[1][-1])) <= .02 and np.max(np.abs(snap[1])) < .01:
                        self.post_hold = ref[1][-1].copy(); self.post_phase = 'hold'
                    elif elapsed > ref[0][-1]+10:
                        raise ValueError('post-motion final position/velocity did not settle')
            self._publish_reference(q, dq, ddq)
        except Exception as exc:
            self.post_fault = str(exc); self.active = False
            rospy.logerr('Cycle stopped: %s', exc)
