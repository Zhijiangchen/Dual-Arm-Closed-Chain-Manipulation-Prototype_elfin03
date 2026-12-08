#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import ast
import os
import unittest


class ControllerSnapshotContractTest(unittest.TestCase):
    def test_transport_enable_matches_matlab_state7_without_extra_gate(self):
        script = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "scripts",
            "dual_elfin03_grasp_controller.py"))
        with open(script, "r") as stream:
            source = stream.read()
        self.assertIn("transport_enabled = transport_requested", source)
        self.assertNotIn("TransportSafetyGate", source)
        self.assertNotIn("transport_safety_gate", source)
        self.assertNotIn("transport_tripped", source)
        self.assertNotIn("returning to Stage-3 grasp hold", source)

    def test_runtime_diagnostics_expose_loaded_force_gate(self):
        script = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "scripts",
            "dual_elfin03_grasp_controller.py"))
        with open(script, "r") as stream:
            source = stream.read()
        self.assertIn('status["stable_time"]', source)
        self.assertIn('self.p["force_tolerance"]', source)

    def test_timer_unpacks_every_snapshot_field(self):
        script = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "scripts",
            "dual_elfin03_grasp_controller.py"))
        with open(script, "rb") as stream:
            tree = ast.parse(stream.read(), filename=script)

        functions = dict(
            (node.name, node) for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef))
        snapshot_lengths = []
        for node in ast.walk(functions["_snapshot"]):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                snapshot_lengths.append(len(node.value.elts))

        unpack_lengths = []
        for node in ast.walk(functions["_timer"]):
            if (isinstance(node, ast.Assign)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "snapshot"):
                for target in node.targets:
                    if isinstance(target, (ast.Tuple, ast.List)):
                        unpack_lengths.append(len(target.elts))

        self.assertEqual(snapshot_lengths, [11])
        self.assertEqual(unpack_lengths, snapshot_lengths)


if __name__ == "__main__":
    unittest.main()
