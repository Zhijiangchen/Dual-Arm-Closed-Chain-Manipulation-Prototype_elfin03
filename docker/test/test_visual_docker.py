import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch, Mock, MagicMock
import json

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('visual_docker', ROOT/'docker/visual.py')
visual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visual)


class VisualDockerTest(unittest.TestCase):
    def test_local_box6d_requires_server_model_weights_and_archive(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'foundationpose_env.tar.gz'):
                visual.validate_box6d(Path(directory))

    def test_local_session_uses_gpu_pose_and_no_ssh(self):
        session = visual.LocalSession(ROOT, 'local123', False, True, ['project_loop:=false'])
        pose, camera, ros = session.commands()
        self.assertEqual(session.names, ['rrt_pose_local123', 'rrt_vision_local123', 'rrt_ros_local123'])
        self.assertIn('local_pose', pose)
        self.assertIn('/opt/rrt_visual_grasp/scripts/cloud_capture.py', camera)
        self.assertIn('http://127.0.0.1:18765', camera)
        self.assertNotIn('start_visual_cycle.py', camera)
        self.assertIn('pose_file:=/visual_data/local123/latest_pose.json', ros)

    def test_display_defaults_on_and_headless_reaches_camera_only(self):
        camera, ros = visual.Session(ROOT, 'gui', True, False, []).commands()
        self.assertNotIn('--no-display', camera)
        camera, ros = visual.Session(ROOT, 'headless', True, False, [], no_display=True).commands()
        self.assertIn('--no-display', camera)
        self.assertNotIn('--no-display', ros)

    def test_check_prepares_host_output_before_starting_containers(self):
        events = []
        with patch.object(visual.sys, 'platform', 'linux'), \
             patch.object(visual.sys, 'argv', ['visual.py', 'check', '--cloud']), \
             patch.object(visual, 'prepare_output', side_effect=lambda root: events.append('prepare')), \
             patch.object(visual.subprocess, 'run', side_effect=lambda *a, **k: events.append('run')), \
             patch.object(visual.subprocess, 'call', side_effect=lambda *a, **k: events.append('call') or 0):
            self.assertEqual(visual.main(), 0)
        self.assertEqual(events, ['run', 'prepare', 'run', 'call'])

    def test_unwritable_output_has_actionable_error(self):
        root = MagicMock()
        folder = root.__truediv__.return_value.__truediv__.return_value
        folder.__truediv__.return_value.open.side_effect = PermissionError('denied')
        with self.assertRaisesRegex(RuntimeError, 'ownership'):
            visual.prepare_output(root)

    def test_both_containers_use_same_session_pose_path(self):
        session = visual.Session(ROOT, 'test123', False, False, ['project_loop:=true'])
        camera, ros = session.commands()
        self.assertIn('--capture-only', camera)
        self.assertIn('/visual_data/test123/latest_pose.json', camera)
        self.assertIn('pose_file:=/visual_data/test123/latest_pose.json', ros)
        self.assertIn('project_loop:=true', ros)
        self.assertNotIn('roslaunch', camera)
        self.assertIn('real_stage1234.launch', ros)

    def test_vision_only_never_launches_robot_bringup(self):
        session = visual.Session(ROOT, 'inspect', True, False, [])
        camera, ros = session.commands()
        self.assertIn('visual_grasp.launch', ros)
        self.assertNotIn('real_stage1234.launch', ros)
        self.assertNotIn('finish_cycle:=true', ros)

    def test_rejects_overriding_shared_transport_contract(self):
        for arg in ['pose_file:=/tmp/old.json', 'target_source:=manual', '--password=secret']:
            with self.assertRaises(ValueError):
                visual.Session(ROOT, 'id', False, False, [arg])

    def test_no_docker_socket_or_host_python_dependencies(self):
        compose = (ROOT/'docker/docker-compose.vision.yml').read_text()
        self.assertNotIn('/var/run/docker.sock', compose)
        self.assertNotIn('privileged:', compose)
        self.assertIn('../outputs/visual_grasp:/visual_data', compose)

    def test_stale_and_bad_quality_pose_cannot_trigger_ros_start(self):
        pose = dict(capture_time_unix=101, units='m', quality={'consistent': True})
        self.assertTrue(visual.fresh_pose(pose, 100, 102))
        self.assertFalse(visual.fresh_pose(pose, 103, 104))
        self.assertFalse(visual.fresh_pose(pose, 100, 110))
        pose['quality']['consistent'] = False
        self.assertFalse(visual.fresh_pose(pose, 100, 102))

    def test_camera_exit_stops_containers_and_does_not_start_ros(self):
        session = visual.Session(ROOT, 'failure', False, False, [])
        session.folder = Mock()
        camera = Mock(); camera.poll.return_value = 1
        with patch.object(visual.subprocess, 'Popen', return_value=camera) as launch:
            with patch.object(session, 'stop') as stop:
                with self.assertRaisesRegex(RuntimeError, 'before ROS startup'):
                    session.run(5)
                self.assertEqual(launch.call_count, 1)
                stop.assert_called_once_with([camera])

    def test_cleanup_targets_only_owned_named_containers_in_reverse_order(self):
        session = visual.Session(ROOT, 'owned', False, False, [])
        with patch.object(visual.subprocess, 'run') as run:
            session.stop([])
        self.assertEqual([c.args[0][-1] for c in run.call_args_list],
                         ['rrt_ros_owned', 'rrt_vision_owned'])
        self.assertTrue(all(c.args[0][1] == 'stop' for c in run.call_args_list))

    def test_fresh_pose_starts_ros_then_cleans_up_after_ros_exit(self):
        session = visual.Session(ROOT, 'success', False, False, [])
        session.folder = MagicMock()
        session.folder.__truediv__.return_value.read_text.return_value = json.dumps(
            dict(capture_time_unix=100, units='m', quality={'consistent': True}))
        camera = Mock(); camera.poll.return_value = None
        ros = Mock(); ros.poll.return_value = 0; ros.returncode = 0
        with patch.object(visual.time, 'time', return_value=100):
            with patch.object(visual.subprocess, 'Popen', side_effect=[camera, ros]) as launch:
                with patch.object(session, 'stop') as stop:
                    session.run(5)
        self.assertEqual(launch.call_count, 2)
        self.assertIn('real_stage1234.launch', launch.call_args_list[1].args[0])
        stop.assert_called_once_with([camera, ros])

    def test_camera_failure_after_ros_start_stops_the_ros_session(self):
        session = visual.Session(ROOT, 'later_failure', False, False, [])
        session.folder = MagicMock()
        session.folder.__truediv__.return_value.read_text.return_value = json.dumps(
            dict(capture_time_unix=100, units='m', quality={'consistent': True}))
        camera = Mock(); camera.poll.side_effect = [None, 1]
        ros = Mock(); ros.poll.return_value = None
        with patch.object(visual.time, 'time', return_value=100):
            with patch.object(visual.subprocess, 'Popen', side_effect=[camera, ros]):
                with patch.object(session, 'stop') as stop:
                    with self.assertRaisesRegex(RuntimeError, 'Vision container stopped'):
                        session.run(5)
                    stop.assert_called_once_with([camera, ros])


if __name__ == '__main__': unittest.main()
