"""Exercise actual Stage-2 request construction without a ROS master."""
import ast
import os
import unittest


class Namespace(object):
    def __init__(self, **values): self.__dict__.update(values)


class AlignmentRequestTest(unittest.TestCase):
    def test_each_cycle_aligns_approach_and_preserves_retreat(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'run_online_sequence.py')
        with open(path, 'rb') as stream:
            tree = ast.parse(stream.read(), filename=path)
        tree.body = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == '_plan_stage2']
        for source in ('manual', 'vision'):
            goals = []
            client = Namespace(wait_for_server=lambda timeout: True,
                send_goal=lambda goal, **kwargs: goals.append(goal),
                wait_for_result=lambda timeout: True,
                get_result=lambda: Namespace(success=True))
            ros = Namespace(get_param=lambda key, default: source if key == '~target_source' else default,
                Duration=Namespace(from_sec=lambda value: value), loginfo=lambda *args: None)
            env = dict(rospy=ros, actionlib=Namespace(SimpleActionClient=lambda *args: client),
                       PlanPregraspToGraspAction=object, PlanPregraspToGraspGoal=Namespace,
                       _feedback=lambda stage: None)
            eval(compile(tree, path, 'exec'), env)
            for cycle in range(3):
                env['_plan_stage2']('pregrasp', 30.)
                self.assertFalse(goals[-1].preserve_orientation, source)
                self.assertEqual(goals[-1].retreat_distance, 0.)
                env['_plan_stage2']('placed', 30., retreat_distance=.10)
                self.assertTrue(goals[-1].preserve_orientation, source)
                self.assertEqual(goals[-1].retreat_distance, .10)
