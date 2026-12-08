import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('gate', Path(__file__).resolve().parents[2]/
    'src/rrt_visual_grasp/src/rrt_visual_grasp/capture_gate.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class CaptureGateTest(unittest.TestCase):
    def test_old_ack_cannot_release_new_sampling_cycle(self):
        command = {'state': 'paused', 'token': 'new'}
        with patch('builtins.open', return_value=io.StringIO(json.dumps(
                {'state': 'paused', 'token': 'old'}))), \
             patch.object(gate.time, 'time', side_effect=[0, 0, 2]), \
             patch.object(gate.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'planning will not start'):
                gate.wait_paused('pose', command, timeout=1)

    def test_current_pause_ack_allows_planning(self):
        command = {'state': 'paused', 'token': 'new'}
        with patch('builtins.open', return_value=io.StringIO(json.dumps(command))):
            gate.wait_paused('pose', command)

    def test_resume_and_pause_each_have_unique_token(self):
        with patch.object(gate, 'write_json') as write:
            resumed = gate.request('pose', 'running')
            paused = gate.request('pose', 'paused')
            self.assertNotEqual(resumed['token'], paused['token'])
            self.assertEqual(write.call_args.args[0], 'pose.control.json')

    def test_unreadable_control_does_not_resume_vision(self):
        with patch('builtins.open', side_effect=PermissionError(13, 'denied')):
            with self.assertRaises(PermissionError): gate.read_command('pose')
