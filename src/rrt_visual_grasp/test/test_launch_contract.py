import os
import re
import unittest
import xml.etree.ElementTree as ET


SOURCE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


class LaunchContractTest(unittest.TestCase):
    def test_added_launch_arguments_and_includes_resolve(self):
        paths = ['dual_elfin03_bringup/launch/real_stage1234.launch',
                 'dual_elfin03_grasp/launch/online_sequence.launch',
                 'rrt_visual_grasp/launch/visual_grasp.launch']
        for relative in paths:
            root = ET.parse(os.path.join(SOURCE, relative)).getroot()
            declared = set(arg.get('name') for arg in root.findall('arg'))
            for item in root.iter():
                for value in item.attrib.values():
                    for name in re.findall(r'\$\(arg ([^)]+)\)', value):
                        self.assertIn(name, declared, relative+': '+name)
            for include in root.iter('include'):
                match = re.match(r'\$\(find ([^)]+)\)/(.*)', include.get('file'))
                if not match: continue
                path = os.path.join(SOURCE, match.group(1), match.group(2))
                self.assertTrue(os.path.isfile(path), path)
                target = ET.parse(path).getroot()
                supported = set(a.get('name') for a in target.findall('arg'))
                passed = set(a.get('name') for a in include.findall('arg'))
                self.assertFalse(passed-supported, str(passed-supported))
                required = set(a.get('name') for a in target.findall('arg')
                               if a.get('default') is None and a.get('value') is None)
                self.assertFalse(required-passed, str(required-passed))

    def test_message_definitions_present(self):
        root = os.path.join(SOURCE, 'dual_elfin03_msgs')
        with open(os.path.join(root, 'srv', 'CycleCommand.srv')) as stream: service = stream.read()
        self.assertIn('trajectory_msgs/JointTrajectory secondary', service)
        with open(os.path.join(root, 'CMakeLists.txt')) as stream: cmake = stream.read()
        self.assertIn('add_service_files(FILES CycleCommand.srv)', cmake)
        with open(os.path.join(root, 'action', 'PlanPregraspToGrasp.action')) as stream: action = stream.read()
        self.assertIn('float64 retreat_distance', action)
        self.assertIn('bool preserve_orientation', action)
