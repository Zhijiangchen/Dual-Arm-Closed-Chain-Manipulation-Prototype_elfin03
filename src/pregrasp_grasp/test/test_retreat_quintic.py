"""Exercise the real Cartesian generator with an analytic translational plant."""
import ast
import os
import unittest
import math
import numpy as np
from dual_elfin03_planner.config_node import ConfigNode
from pregrasp_grasp.math_utils import quintic_scaling, pose_error_current_desired
from pregrasp_grasp.validation_environment import validation_obstacle_with_allowed_contacts


class RetreatQuinticTest(unittest.TestCase):
    def test_retreat_start_allows_only_configured_tool_object_contacts(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'src', 'pregrasp_grasp', 'plan_pregrasp_to_grasp.py')
        with open(path, 'rb') as stream: tree = ast.parse(stream.read())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'plan_pregrasp_to_grasp']
        pairs = [['gripper_body_l', 'harvest_object'], ['gripper_body_r', 'harvest_object']]
        for distance in (-.1, .06):
            obstacle = ConfigNode.from_mapping({'nq': 12})
            options = ConfigNode.from_mapping({'approachDistance': distance,
                'allowHarvestToolContact': True, 'contactObjectName': 'harvest_object',
                'allowedContactBodyNames': ['gripper_body_l', 'gripper_body_r']})
            def valid(q, checked):
                self.assertEqual(getattr(checked, 'allowedEnvironmentContactPairs', []), pairs if distance < 0 else [])
                return False, ConfigNode.from_mapping({'reason': 'environment_collision',
                    'collidingEnvironmentPairs': [['wrist', 'table']]})
            env = dict(np=np, fill_planner_defaults=lambda cfg, opts: opts,
                       RRT_StateValid=valid,
                       validation_obstacle_with_allowed_contacts=validation_obstacle_with_allowed_contacts)
            eval(compile(tree, path, 'exec'), env)
            with self.assertRaisesRegex(ValueError, "wrist.*table"):
                env['plan_pregrasp_to_grasp'](ConfigNode.from_mapping({'nq': 12}), obstacle, np.zeros(12), options)
            self.assertFalse(hasattr(obstacle, 'allowedEnvironmentContactPairs'))

    def test_both_tools_retreat_opposite_their_own_z_and_stop_at_boundary(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'src', 'pregrasp_grasp', 'plan_pregrasp_to_grasp.py')
        with open(path, 'rb') as stream: tree = ast.parse(stream.read())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                     n.name in ('_translation_z', '_cartesian_approach')]
        left = np.eye(4); right = np.diag([-1., 1., -1., 1.])
        def fk(cfg, q):
            a, b = left.copy(), right.copy()
            a[2, 3] = q[0]; b[2, 3] = q[6]
            return ConfigNode.from_mapping({'TWorldLeftTCP': a, 'TWorldRightTCP': b})
        derivative = np.zeros(12); derivative[0] = -.1; derivative[6] = .1
        def integrate(cfg, q, start, end, *args):
            return q+(end-start)*derivative, ConfigNode.from_mapping({'success': True})
        def kin(cfg, q):
            poses = fk(cfg, q)
            return None, None, poses.TWorldLeftTCP, poses.TWorldRightTCP, None, None
        env = dict(np=np, math=math, ConfigNode=ConfigNode, rm75_fk=fk,
            quintic_scaling=quintic_scaling, pose_error_current_desired=pose_error_current_desired,
            _integrate_interval=integrate, _path_derivative=lambda *a: derivative,
            _path_second_derivative=lambda *a: np.zeros(12), _dual_kinematics=kin)
        eval(compile(tree, path, 'exec'), env)
        options = ConfigNode.from_mapping({'sampleTime': .02, 'approachDuration': 5.,
            'approachDistance': -.1, 'positionTolerance': 1e-5, 'orientationTolerance': 1e-5})
        t, q, dq, ddq, report = env['_cartesian_approach'](
            ConfigNode.from_mapping({'nq': 12}), np.zeros(12), options)
        self.assertTrue(report.success)
        np.testing.assert_allclose(q[-1, [0, 6]], [-.1, .1])
        np.testing.assert_allclose(dq[[0, -1]], 0, atol=1e-12)
        np.testing.assert_allclose(ddq[[0, -1]], 0, atol=1e-12)
        np.testing.assert_allclose(report.TWorldLeftGoal[:3, :3], left[:3, :3])
        np.testing.assert_allclose(report.TWorldRightGoal[:3, :3], right[:3, :3])
