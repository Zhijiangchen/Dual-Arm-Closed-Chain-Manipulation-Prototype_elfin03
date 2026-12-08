"""Cycle orchestration. Planning is separate from the single streaming owner."""
import json
import time
import numpy as np
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from dual_elfin03_msgs.srv import CycleCommand, CycleCommandRequest
from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
from dual_elfin03_planner.elfin03_fk import rm75_fk
from dual_elfin03_planner.kinematics_utils import rotation_to_rpy
from dual_elfin03_grasp.transport_scene import placed_object_pose
from dual_elfin03_planner.obstacle_create import obstacle_create
from dual_elfin03_planner.scene_update import update_scene
from dual_elfin03_planner.plan_rrt_trajectory_fast import plan_rrt_trajectory_fast
from dual_elfin03_planner.ros_conversions import reorder_joint_positions


def visual_targets():
    rospy.wait_for_service('/visual_grasp/sample', timeout=60)
    result = rospy.ServiceProxy('/visual_grasp/sample', Trigger)()
    if not result.success: raise RuntimeError(result.message)
    data = json.loads(result.message)
    if data['status'] != 'READY' or time.time()-data['completed_at'] > 5:
        raise RuntimeError('Visual snapshot is stale')
    for arm in ('left', 'right'):
        rospy.set_param('~'+arm+'_target_xyz', data['arms'][arm]['target_xyz'])
        rospy.set_param('~'+arm+'_target_rpy_degrees', data['arms'][arm]['target_rpy_degrees'])
    rospy.set_param('/visual_grasp/scene', data['scene'])
    rospy.loginfo('Vision pregrasp targets (world): left=%s right=%s',
                  data['arms']['left']['target_xyz'], data['arms']['right']['target_xyz'])
    return data


class CycleCoordinator(object):
    def __init__(self, home, params):
        self.home = home
        self.params = params
        self.loop = bool(rospy.get_param('~project_loop', False))
        self.mode = rospy.get_param('~target_source', 'manual')
        self.cfg = dual_arm_efin3_config(yaml_path=rospy.get_param('~planner_config'),
                                        urdf_path=rospy.get_param('~urdf_path'))
        self.home_q = reorder_joint_positions(home.name, home.position, self.cfg.jointNames)
        self.source_scene = dict(xyz=list(self.cfg.environment.harvestRegion.xyz),
                                 rpy=list(self.cfg.environment.harvestRegion.rpy),
                                 size=list(self.cfg.environment.harvestRegion.size))
        self.proxy = rospy.ServiceProxy('/dual_elfin03_cycle/command', CycleCommand)
        self.state_pub = rospy.Publisher('/dual_elfin03_cycle/state', String, queue_size=1, latch=True)

    def state(self, name):
        self.state_pub.publish(String(data=name))
        rospy.loginfo('Project cycle: %s', name)

    def command(self, command, first=None, second=None):
        req = CycleCommandRequest(command=command)
        if first is not None: req.trajectory = first
        if second is not None: req.secondary = second
        result = self.proxy(req)
        if not result.success: raise RuntimeError(result.message)
        return result.message

    def wait(self, state, timeout):
        deadline = time.time()+timeout
        while not rospy.is_shutdown() and time.time() < deadline:
            if self.command('status') == state: return
            rospy.sleep(.1)
        raise RuntimeError('Cycle timed out waiting for '+state)

    def measured(self):
        return rospy.wait_for_message(self.params['ros']['joint_state_topic'], JointState, timeout=2)

    def execute(self, message):
        self.command('execute', message)
        # Controller retimes to physical limits; allow the configured execution budget.
        self.wait('hold', float(rospy.get_param('~cycle_execution_timeout', 1800.)))

    def run(self, stage2, visual, plan_stage1, plan_stage2, trajectory_message, timeout):
        rospy.wait_for_service('/dual_elfin03_cycle/command', timeout=timeout)
        try:
            # Initial controller auto-start can need streaming readiness.
            deadline = time.time()+60
            while time.time() < deadline:
                res = self.proxy(CycleCommandRequest(command='status'))
                if res.success: break
                rospy.sleep(.1)
            else: raise RuntimeError('grasp controller did not start')
            while not rospy.is_shutdown():
                self.state('grasp_transport')
                self.wait('transport_complete', float(rospy.get_param('~cycle_execution_timeout', 1800.)))
                snapshot = json.loads(self.command('transport_snapshot'))
                current = JointState(name=snapshot['joint_names'], position=snapshot['positions'])
                current.header.stamp = rospy.Time.now()
                q = reorder_joint_positions(current.name, current.position, self.cfg.jointNames)
                fk = rm75_fk(self.cfg, q)
                scene = visual['scene'] if visual else self.source_scene
                center = placed_object_pose(fk.TWorldLeftTCP, snapshot['object_left'],
                                            snapshot['delta'], snapshot['delta_initial'])
                right_center = placed_object_pose(fk.TWorldRightTCP, snapshot['object_right'],
                                                  snapshot['delta'], snapshot['delta_initial'])
                placed = dict(xyz=center[:3, 3].tolist(), rpy=rotation_to_rpy(center[:3, :3]).tolist(), size=scene['size'])
                rospy.set_param('/dual_elfin03_cycle/placement_snapshot', dict(
                    transport=snapshot, source_scene=scene, placed_scene=placed,
                    right_object=right_center.tolist()))
                rospy.loginfo('Placed object from measured transport baseline: xyz=%s; left/right center difference=%.6f m',
                              placed['xyz'], np.linalg.norm(center[:3, 3]-right_center[:3, 3]))
                rospy.set_param('/visual_grasp/scene', placed)
                # Plan retreat first; failed planning retains transport hold and no release.
                self.state('planning_retreat')
                retreat = plan_stage2(current, timeout, retreat_distance=.10)
                self.command('release')
                self.state('retreat')
                self.execute(retreat.trajectory)
                current = self.measured()
                q = reorder_joint_positions(current.name, current.position, self.cfg.jointNames)
                update_scene(self.cfg, placed)
                self.state('planning_home')
                path, report = plan_rrt_trajectory_fast(q, self.home_q, self.cfg, obstacle_create(self.cfg),
                    {'maxTotalTime': timeout, 'velocityScale': rospy.get_param('~speed_scale', 1.),
                     'accelerationScale': rospy.get_param('~speed_scale', 1.)**2})
                if not report.success: raise RuntimeError('Home RRT failed: '+str(report.message))
                self.state('return_home')
                self.execute(trajectory_message((path.time, path.position, path.velocity, path.acceleration), self.cfg.jointNames))
                self.state('complete')
                rospy.loginfo('Cycle complete: released, retreated 0.10 m, returned to recorded home')
                if not self.loop: return
                self.state('sampling' if self.mode == 'vision' else 'planning_next_cycle')
                visual = visual_targets() if self.mode == 'vision' else None
                # Manual cycles assume the same object has been replenished at the configured source.
                if self.mode == 'manual': rospy.set_param('/visual_grasp/scene', self.source_scene)
                stage1 = plan_stage1(timeout)
                stage2 = plan_stage2(stage1.selected_goal_state, timeout)
                self.command('reload', stage1.trajectory, stage2.trajectory)
        except Exception:
            self.state('fault')
            try: self.command('stop')
            except Exception: pass
            raise
