#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import division
import json
import os
import threading
import time
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse
from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
from dual_elfin03_planner.elfin03_fk import rm75_fk, _get_transform
from dual_elfin03_planner.kinematics_utils import rotation_to_rpy
from pregrasp_grasp.config import load_pregrasp_grasp_config
from rrt_visual_grasp.pose_window import PoseWindow, transform, quaternion, grasp_targets
from rrt_visual_grasp.capture_gate import request as capture_request, wait_paused
from rrt_visual_grasp.sampling import collect_window


class VisualGrasp(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.p = rospy.get_param('~')
        self.cfg = dual_arm_efin3_config(yaml_path=self.p['planner_config'],
                                         urdf_path=self.p['urdf_path'])
        rm75_fk(self.cfg, np.zeros(12))
        self.world_base = dict((arm, _get_transform(self.cfg.robot, getattr(
            self.cfg, arm+'BaseName'))) for arm in ('left', 'right'))
        self.stage = load_pregrasp_grasp_config(self.p['stage_config'])
        self.handeye = {}
        self.calibration_status = {}
        for arm in ('left', 'right'):
            with open(os.path.expanduser(self.p[arm+'_handeye'])) as stream:
                data = json.load(stream)
            self.handeye[arm] = transform(data.get('selected', {}).get(
                'T_base_camera', data.get('T_base_camera')))
            self.calibration_status[arm] = data.get('status', 'unknown')
        self.feedback = rospy.Publisher('/visual_grasp/feedback', String, queue_size=1, latch=True)
        self.pubs = dict((name, rospy.Publisher('/'+name, PoseStamped, queue_size=1, latch=True))
                         for name in ['object_pose_camera', 'object_pose_left_base',
                                      'object_pose_right_base', 'pregrasp_left', 'pregrasp_right',
                                      'grasp_left', 'grasp_right'])
        rospy.Service('/visual_grasp/sample', Trigger, self.sample)

    def publish(self, name, matrix, frame):
        msg = PoseStamped(); msg.header.stamp = rospy.Time.now(); msg.header.frame_id = frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = matrix[:3, 3]
        q = quaternion(matrix[:3, :3])
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.pubs[name].publish(msg)

    def sample(self, request):
        if not self.lock.acquire(False):
            return TriggerResponse(False, 'sampling already in progress')
        sampling_diagnostics = None
        try:
            pose_file = os.path.expanduser(self.p['pose_file'])
            gated = self.p.get('pause_capture_after_sample', False)
            if gated: capture_request(pose_file, 'running')
            def read_pose():
                with open(pose_file) as stream:
                    return json.load(stream)
            def report_sampling(data):
                payload = json.dumps(data)
                self.feedback.publish(String(data=payload))
                rospy.loginfo('Visual sampling progress: %s', payload)
            window, last, sampling_diagnostics = collect_window(
                read_pose, self.p, report_sampling, rospy.is_shutdown,
                clock=time.time, sleep=rospy.sleep)
            start = window.start
            rospy.loginfo('Visual sampling diagnostics: %s', json.dumps(sampling_diagnostics))
            if gated:
                command = capture_request(pose_file, 'paused')
                wait_paused(pose_file, command, shutdown=rospy.is_shutdown)
                rospy.loginfo('Vision worker paused; remaining cycle uses the fixed sampled targets')
            camera_object = window.mean()
            mean_center = np.mean(window.centers, axis=0)
            spread = max(np.linalg.norm(c-mean_center) for c in window.centers)
            angles = [np.arccos(np.clip((np.trace(camera_object[:3, :3].T.dot(t[:3, :3]))-1)/2, -1, 1)) for t in window.samples]
            if spread > self.p.get('maximum_position_spread_m', .03) or max(angles) > np.radians(self.p.get('maximum_rotation_spread_degrees', 10)):
                raise ValueError(
                    'Object moved or pose estimates were inconsistent during sampling: '
                    'samples=%d, max_position_deviation=%.4f m (limit=%.4f m), '
                    'max_rotation_deviation=%.2f degrees (limit=%.2f degrees)' % (
                        len(window.samples), spread,
                        self.p.get('maximum_position_spread_m', .03),
                        np.degrees(max(angles)),
                        self.p.get('maximum_rotation_spread_degrees', 10)))
            out = {'status': 'READY', 'cycle_start': start, 'completed_at': time.time(),
                   'sampling_diagnostics': sampling_diagnostics,
                   'sample_count': len(window.samples), 'frame_id': self.cfg.worldName,
                   'symmetry_corrections': window.symmetry_corrections,
                   'object_frame_id': self.p.get('object_frame_id', 'object'),
                   'center_camera_m': mean_center.tolist(),
                   'maximum_center_deviation_m': float(spread),
                   'maximum_rotation_deviation_degrees': float(np.degrees(max(angles))),
                   'calibration_status': self.calibration_status, 'arms': {}}
            pending_poses = [('object_pose_camera', camera_object, last.get('camera_frame', 'color_optical_frame'))]
            world_objects = []
            for arm in ('left', 'right'):
                base_object = self.handeye[arm].dot(camera_object)
                world_object = self.world_base[arm].dot(base_object)
                world_objects.append(world_object)
                object_tcp = transform(self.p['object_to_'+arm+'_tcp']).copy()
                if self.p.get('tcp_offsets_from_center', True):
                    object_tcp[:3, 3] += window.center_object
                grasp, pre = grasp_targets(world_object, object_tcp,
                                            float(self.stage.planning.approachDistance))
                pending_poses.append(('object_pose_'+arm+'_base', base_object, getattr(self.cfg, arm+'BaseName')))
                out['arms'][arm] = {'grasp': grasp.tolist(), 'pregrasp': pre.tolist(),
                    'target_xyz': pre[:3, 3].tolist(),
                    'target_rpy_degrees': np.degrees(rotation_to_rpy(pre[:3, :3])).tolist()}
            discrepancy = np.linalg.norm(world_objects[0][:3, 3]-world_objects[1][:3, 3])
            relative = world_objects[0][:3, :3].T.dot(world_objects[1][:3, :3])
            angle = np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1))
            if discrepancy > self.p.get('handeye_agreement_m', .05) or angle > np.radians(self.p.get('handeye_agreement_degrees', 10)):
                raise ValueError('Left/right world object disagreement: %.4f m, %.2f degrees' % (discrepancy, np.degrees(angle)))
            out['world_disagreement_m'] = float(discrepancy)
            out['world_disagreement_degrees'] = float(np.degrees(angle))
            for arm in ('left', 'right'):
                pending_poses.append(('pregrasp_'+arm, np.asarray(out['arms'][arm]['pregrasp']), self.cfg.worldName))
                pending_poses.append(('grasp_'+arm, np.asarray(out['arms'][arm]['grasp']), self.cfg.worldName))
            # Collision box uses the CAD geometric center, not the CAD origin.
            center = window.center_object
            world = world_objects[0].copy()
            world[:3, 3] = .5*(world_objects[0][:3, 3]+world_objects[1][:3, 3])
            out['scene'] = dict(xyz=(world[:3, 3]+world[:3, :3].dot(center)).tolist(),
                                rpy=rotation_to_rpy(world[:3, :3]).tolist(), size=self.p['object_size'])
            out['world_object'] = world.tolist()
            if time.time()-window.stamps[-1] > window.max_age:
                raise ValueError('Sample expired while pausing or computing targets; no targets returned')
            for name, matrix, frame in pending_poses:
                self.publish(name, matrix, frame)
            payload = json.dumps(out)
            self.feedback.publish(String(data=payload))
            rospy.loginfo('Visual world targets: %s', payload)
            return TriggerResponse(True, payload)
        except Exception as exc:
            if self.p.get('pause_capture_after_sample', False):
                try: capture_request(os.path.expanduser(self.p['pose_file']), 'paused')
                except (IOError, OSError): pass
            self.feedback.publish(String(data=json.dumps({'status': 'FAILED', 'message': str(exc),
                                                         'sampling_diagnostics': sampling_diagnostics})))
            return TriggerResponse(False, str(exc))
        finally:
            self.lock.release()


if __name__ == '__main__':
    rospy.init_node('visual_grasp_node'); VisualGrasp(); rospy.spin()
