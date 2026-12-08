#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Standard ROS conversion of Copy_of_rm75_joint_control grasp logic."""
from __future__ import absolute_import, division, print_function

import math
import os
import threading
import traceback

import numpy as np
import rospy
from geometry_msgs.msg import WrenchStamped
from scipy.io import loadmat
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, Int8, UInt8
from std_srvs.srv import Trigger, TriggerResponse
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from dual_elfin03_adaptive_compliance import (
    AdaptiveAdmittanceIdentifier, ContactDetector, FTPreprocessor,
    GraspAdmittance)
from dual_elfin03_closed_chain_transport import (
    ClosedChainTransportCoordinator, JdotQdotEstimator,
    ObjectQuinticReference, RelativeAccelerationEstimator,
    TransportStateIntegrator, activation_scale)
from dual_elfin03_grasp import (
    GraspReferenceGenerator, GraspSupervisor,
    adaptive_identification_enabled, joint_trajectory_to_reference,
    retime_reference_to_velocity_limits)
from dual_elfin03_grasp.cycle_execution import CycleExecution
from dual_elfin03_grasp.transport_scene import check_transport_orientation
from dual_elfin03_hybrid_force_position import (
    TransportBaselineCapture, transport_grasp_target)
from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
from dual_elfin03_planner.elfin03_fk import rm75_fk
from dual_elfin03_planner.relative_kinematics import dual_relative_kinematics
from dual_elfin03_planner.ros_conversions import reorder_joint_positions
from dual_elfin03_trajectory_control.computed_torque import interpolate_reference
from pregrasp_grasp.math_utils import (
    master_slave_coordinator, pose_error_current_desired,
    relative_pose_error, relative_twist_from_absolute)


def _reference(path, name):
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(path):
        raise IOError("{} reference not found: {}".format(name, path))
    source = loadmat(path)
    for field in ("time", "q", "dq", "ddq"):
        if field not in source:
            raise ValueError("{} lacks field {}".format(path, field))
    time_values = np.asarray(source["time"], dtype=float).reshape(-1)
    arrays = [np.asarray(source[field], dtype=float) for field in ("q", "dq", "ddq")]
    if (time_values.size < 2 or np.any(np.diff(time_values) <= 0.0)
            or abs(time_values[0]) > 1.0e-12):
        raise ValueError("{} time must start at zero and increase".format(name))
    if any(value.shape != (time_values.size, 12) for value in arrays):
        raise ValueError("{} q/dq/ddq must be N x 12".format(name))
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise ValueError("{} contains NaN/Inf".format(name))
    return (time_values,) + tuple(arrays)


def _wrench_vector(message):
    w = message.wrench
    return np.asarray([w.force.x, w.force.y, w.force.z,
                       w.torque.x, w.torque.y, w.torque.z], dtype=float)


def _pose_from_xyz_rpy(xyz, rpy):
    """MATLAB eul2rotm([yaw pitch roll], 'ZYX') equivalent."""
    roll, pitch, yaw = np.asarray(rpy, dtype=float).reshape(3)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr]])
    result = np.eye(4); result[:3, :3] = rotation
    result[:3, 3] = np.asarray(xyz, dtype=float).reshape(3)
    return result


class DualElfin03GraspController(CycleExecution):
    def __init__(self):
        self.p = rospy.get_param("/grasp_control")
        if not bool(self.p["enabled"]):
            raise RuntimeError("grasp_control.enabled is false")
        self.period = float(self.p["control_period"])
        self.last_control_cycle_stamp = None
        watchdog = self.p["timing_watchdog"]
        self.overrun_limit = self.period*float(watchdog["overrun_factor"])
        self.maximum_consecutive_overruns = int(
            watchdog["maximum_consecutive_overruns"])
        self.consecutive_control_overruns = 0
        self.sensor = rospy.get_param("/force_sensor")
        self.input_is_preprocessed = bool(self.sensor["input_is_preprocessed"])
        self.require_external_tare_ready = bool(
            self.sensor["require_external_tare_ready"])
        self.transport_p = rospy.get_param("/closed_chain_transport")
        self.hybrid_p = rospy.get_param("/hybrid_force_position")
        self._validate_parameters()
        robot_model = self.p["robot_model"]
        self.cfg = dual_arm_efin3_config(
            mounting_mode=str(robot_model["mounting_mode"]),
            base_xyz_world=robot_model["base_xyz_world"],
            base_rpy_world=robot_model["base_rpy_world"],
            yaml_path=str(rospy.get_param("~planner_config")),
            urdf_path=str(rospy.get_param("~urdf_path")), load_robot_model=True)
        self._load_and_assemble_reference()
        self._build_blocks()
        self.lock = threading.Lock()
        self.q = self.dq = None
        self.joint_stamp = None
        self.left_raw = self.right_raw = None
        self.left_stamp = self.right_stamp = None
        self.left_tare_ready = self.right_tare_ready = False
        self.left_control_valid = self.right_control_valid = False
        self.active = False
        self.start_stamp = None
        self.auto_start = bool(self.p["auto_start"])
        self.require_streaming_ready = bool(
            self.p["ros"]["require_streaming_ready"])
        self.streaming_ready = not self.require_streaming_ready
        self.execution_started = False

        ros = self.p["ros"]
        self.reference_pub = rospy.Publisher(
            ros["streaming_reference_topic"], JointTrajectoryPoint, queue_size=1)
        self.state_pub = rospy.Publisher(ros["state_topic"], UInt8, queue_size=1, latch=True)
        self.diag_pub = rospy.Publisher(
            ros["diagnostics_topic"], Float64MultiArray, queue_size=1)
        self.complete_pub = rospy.Publisher(
            ros["complete_topic"], Bool, queue_size=1, latch=True)
        self.pregrasp_active_pub = rospy.Publisher(
            ros["pregrasp_active_topic"], Bool, queue_size=1, latch=True)
        self.ft_mode_pub = rospy.Publisher(
            ros["ft_mode_topic"], Int8, queue_size=1, latch=True)
        transport_ros = self.transport_p["ros"]
        self.transport_state_pub = rospy.Publisher(
            transport_ros["state_topic"], UInt8, queue_size=1, latch=True)
        self.transport_complete_pub = rospy.Publisher(
            transport_ros["complete_topic"], Bool, queue_size=1, latch=True)
        self.transport_diag_pub = rospy.Publisher(
            transport_ros["diagnostics_topic"], Float64MultiArray, queue_size=1)
        rospy.Subscriber(ros["joint_state_topic"], JointState,
                         self._joint_callback, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber(ros["left_wrench_topic"], WrenchStamped,
                         self._left_callback, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber(ros["right_wrench_topic"], WrenchStamped,
                         self._right_callback, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber(ros["streaming_ready_topic"], Bool,
                         self._streaming_ready_callback, queue_size=1)
        rospy.Subscriber(self.sensor["left_ready_topic"], Bool,
                         self._left_ready_callback, queue_size=1)
        rospy.Subscriber(self.sensor["right_ready_topic"], Bool,
                         self._right_ready_callback, queue_size=1)
        rospy.Subscriber(self.sensor["left_valid_topic"], Bool,
                         self._left_valid_callback, queue_size=1)
        rospy.Subscriber(self.sensor["right_valid_topic"], Bool,
                         self._right_valid_callback, queue_size=1)
        self.init_cycle_execution()
        rospy.Service(ros["start_service"], Trigger, self._locked_start)
        rospy.Service(ros["stop_service"], Trigger, self._locked_stop)
        rospy.Timer(rospy.Duration.from_sec(self.period), self._locked_timer)
        rospy.loginfo("adaptive grasp controller ready at %.1f Hz", 1.0/self.period)
        rospy.loginfo(
            "grasp stability gate loaded: F_tol=%.6f N confirm=%.3f s "
            "balance_tol=%.3f N delta_dot_tol=%.6f m/s; "
            "real settling band=%.3f N gain=%.3g m/(s*N) hold=%.3f s",
            self.p["force_tolerance"], self.p["grasp_confirm_time"],
            self.p["force_balance_tolerance"],
            self.p["admittance"]["delta_velocity_tolerance"],
            self.p["admittance"]["settling_force_band"],
            self.p["admittance"]["settling_velocity_gain"],
            self.p["admittance"]["settling_hold_duration"])
        rospy.loginfo(
            "state-7 adaptive identification: %s (MATLAB-compatible default: off)",
            "enabled" if self.p["adaptive"].get(
                "update_during_transport", False) else "frozen")

    def _validate_parameters(self):
        """Fail before motion if the YAML contract is internally inconsistent."""
        positive = {
            "control_period": self.p["control_period"],
            "plant_period": self.p["plant_period"],
            "tare_duration": self.p["tare_duration"],
            "contact_confirm_time": self.p["contact_confirm_time"],
            "contact_lost_time": self.p["contact_lost_time"],
            "both_contact_settle_time": self.p["both_contact_settle_time"],
            "force_ramp_duration": self.p["force_ramp_duration"],
            "hard_force_limit": self.p["hard_force_limit"],
            "extra_search_distance": self.p["extra_search_distance"],
            "search_duration": self.p["search_duration"],
            "acceleration_limit_peak_scale": self.p["acceleration_limit_peak_scale"],
            "acceleration_limit_floor": self.p["acceleration_limit_floor"],
            "feedback_timeout": self.p["ros"]["feedback_timeout"],
            "online_reference_timeout": self.p["ros"]["online_reference_timeout"],
            "force_sensor.message_timeout": self.sensor["message_timeout"],
            "force_sensor.low_pass_cutoff_hz": self.sensor["low_pass_cutoff_hz"],
        }
        invalid = [name for name, value in positive.items()
                   if not np.isfinite(float(value)) or float(value) <= 0.0]
        if invalid:
            raise ValueError("positive YAML parameters required: {}".format(
                ", ".join(invalid)))
        watchdog = self.p.get("timing_watchdog", {})
        if (not np.isfinite(float(watchdog.get("overrun_factor", 0.0)))
                or float(watchdog.get("overrun_factor", 0.0)) < 1.0
                or int(watchdog.get("maximum_consecutive_overruns", 0)) < 1):
            raise ValueError(
                "timing_watchdog requires overrun_factor >= 1 and a positive count")
        if float(self.p["ros"]["feedback_timeout"]) < 3.0*self.period:
            raise ValueError(
                "joint feedback_timeout must cover at least three control periods")
        hps = self.sensor["hps_ft060e"]
        if self.input_is_preprocessed:
            sensor_period = 1.0/float(hps["update_rate"])
            if abs(sensor_period-self.period) > 1.0e-12:
                raise ValueError(
                    "HPS processing and grasp control periods differ: {} vs {}"
                    .format(sensor_period, self.period))
        if (float(hps["stale_timeout"]) < 3.0*self.period
                or float(hps["stale_timeout"])
                >= float(self.sensor["message_timeout"])):
            raise ValueError(
                "HPS stale_timeout must cover three control ticks and remain "
                "below force_sensor.message_timeout")
        axis = np.asarray(self.sensor["normal_axis_sensor"], dtype=float).reshape(-1)
        if (axis.size != 3 or not np.all(np.isfinite(axis))
                or abs(np.linalg.norm(axis)-1.0) > 1.0e-12):
            raise ValueError("force_sensor.normal_axis_sensor must be a finite unit 3-vector")
        robot_model = self.p["robot_model"]
        if str(robot_model["mounting_mode"]) not in ("table", "pedestal"):
            raise ValueError("robot_model.mounting_mode must be table or pedestal")
        for name in ("base_xyz_world", "base_rpy_world"):
            value = np.asarray(robot_model[name], dtype=float).reshape(-1)
            if value.size != 3 or not np.all(np.isfinite(value)):
                raise ValueError("robot_model.{} must contain 3 finite values".format(name))
        for name in ("absolute_feedback_diagonal", "relative_feedback_diagonal"):
            value = np.asarray(self.p["task_control"][name], dtype=float).reshape(-1)
            if value.size != 6 or not np.all(np.isfinite(value)):
                raise ValueError("task_control.{} must contain 6 finite values".format(name))
        velocity = np.asarray(self.p["task_control"]["velocity_limits"], dtype=float).reshape(-1)
        if velocity.size != 12 or not np.all(np.isfinite(velocity)) or np.any(velocity <= 0.0):
            raise ValueError("task_control.velocity_limits must contain 12 positive values")
        if not (0.0 <= float(self.p["touch_force_off"])
                <= float(self.p["touch_force_on"])
                < float(self.p["hold_force"])
                < float(self.p["hard_force_limit"])):
            raise ValueError("force thresholds must satisfy 0 <= off <= on < hold < hard")
        if float(self.p.get("force_contact_recovery_time", 0.0)) < 0.0:
            raise ValueError("force_contact_recovery_time must be nonnegative")
        if ("search_completion_position_tolerance" in self.p
                and float(self.p["search_completion_position_tolerance"]) <= 0.0):
            raise ValueError(
                "search_completion_position_tolerance must be positive")
        adm = self.p["admittance"]
        for name in ("mass_initial", "damping_initial", "delta_max",
                     "delta_velocity_max", "force_rate_cutoff_hz"):
            if not np.isfinite(float(adm[name])) or float(adm[name]) <= 0.0:
                raise ValueError("admittance.{} must be positive".format(name))
        for name in ("settling_force_band", "settling_velocity_gain",
                     "settling_hold_duration"):
            if not np.isfinite(float(adm[name])) or float(adm[name]) < 0.0:
                raise ValueError("admittance.{} must be nonnegative".format(name))
        # Zero disables the hardware-only near-target envelope.  When it is
        # enabled it must use the supervisor's single authoritative F_tol;
        # otherwise the admittance can stop under one band while states 5/6/7
        # wait for a different band until the travel limit is exhausted.
        if (float(adm["settling_force_band"]) > 0.0
                and abs(float(adm["settling_force_band"])
                        - float(self.p["force_tolerance"])) > 1.0e-12):
            raise ValueError(
                "admittance.settling_force_band must equal force_tolerance "
                "when the real-hardware settling envelope is enabled")
        adaptive = self.p["adaptive"]
        if (int(adaptive["window_size"]) < 1
                or int(adaptive["minimum_samples"]) < 1
                or int(adaptive["minimum_samples"]) > int(adaptive["window_size"])
                or int(adaptive["update_decimation"]) < 1):
            raise ValueError("adaptive window/sample/decimation values are inconsistent")
        if not (adaptive["environment_damping_min"]
                <= adaptive["initial_environment_damping"]
                <= adaptive["environment_damping_max"]):
            raise ValueError("initial environment damping is outside its YAML bounds")
        if not (adaptive["environment_mass_min"]
                <= adaptive["initial_environment_mass"]
                <= adaptive["environment_mass_max"]):
            raise ValueError("initial environment mass is outside its YAML bounds")
        if not (adaptive["environment_stiffness_min"]
                <= adaptive["initial_environment_stiffness"]
                <= adaptive["environment_stiffness_max"]):
            raise ValueError("initial environment stiffness is outside its YAML bounds")
        if rospy.has_param("/controller/control_period"):
            low_level_period = float(rospy.get_param("/controller/control_period"))
            if abs(low_level_period-self.period) > 1.0e-12:
                raise ValueError(
                    "grasp and low-level control periods differ: {} vs {}".format(
                        self.period, low_level_period))
        transport = self.transport_p
        orientation_limit = float(transport.get('maximum_orientation_drift_degrees', 180.))
        if not np.isfinite(orientation_limit) or not 0. < orientation_limit <= 180.:
            raise ValueError('maximum_orientation_drift_degrees must be in (0, 180]')
        if abs(float(transport["control_period"])-self.period) > 1.0e-12:
            raise ValueError("grasp and transport control periods differ")
        plant_period = float(transport["plant_period"])
        ratio = self.period/plant_period
        if (plant_period <= 0.0 or ratio < 1.0
                or abs(ratio-round(ratio)) > 1.0e-12):
            raise ValueError("control_period must be an integer multiple of transport plant_period")
        for name in ("relative_natural_frequency", "relative_damping_ratio",
                     "absolute_natural_frequency", "absolute_damping_ratio"):
            values = np.asarray(transport[name], dtype=float).reshape(-1)
            if values.size != 6 or not np.all(np.isfinite(values)):
                raise ValueError("closed_chain_transport.{} must contain 6 finite values".format(name))
        if float(transport.get("activation_ramp_duration", 0.0)) < 0.0:
            raise ValueError("closed_chain_transport.activation_ramp_duration must be nonnegative")
        if (str(self.hybrid_p["compliant_axis"]) != "tcp_local_z"
                or not bool(self.hybrid_p["retain_grasp_force_supervisor"])):
            raise ValueError("hybrid YAML must retain the MATLAB TCP-local-Z grasp-force coupling")

    def _load_and_assemble_reference(self, messages=None):
        reference_source = str(rospy.get_param(
            "~reference_source", self.p["ros"]["reference_source"])).strip()
        if messages is not None:
            th, qh, dqh, ddqh = joint_trajectory_to_reference(messages[0], self.cfg.jointNames)
            tg, qg, dqg, ddqg = joint_trajectory_to_reference(messages[1], self.cfg.jointNames)
        elif reference_source == "mat_files":
            th, qh, dqh, ddqh = _reference(
                self.p["home_to_pregrasp_file"], "Home-to-PreGrasp")
            tg, qg, dqg, ddqg = _reference(
                self.p["pregrasp_to_grasp_file"], "PreGrasp-to-Grasp")
        elif reference_source == "online_topics":
            timeout = float(self.p["ros"]["online_reference_timeout"])
            rospy.loginfo("waiting for online Stage-1 and Stage-2 plans")
            stage1 = rospy.wait_for_message(
                str(self.p["ros"]["online_stage1_topic"]),
                JointTrajectory, timeout=timeout)
            stage2 = rospy.wait_for_message(
                str(self.p["ros"]["online_stage2_topic"]),
                JointTrajectory, timeout=timeout)
            th, qh, dqh, ddqh = joint_trajectory_to_reference(
                stage1, self.cfg.jointNames)
            tg, qg, dqg, ddqg = joint_trajectory_to_reference(
                stage2, self.cfg.jointNames)
            rospy.loginfo(
                "online plans received: Stage-1=%d, Stage-2=%d points",
                th.size, tg.size)
        else:
            raise ValueError(
                "reference_source must be mat_files or online_topics")
        timing = self.p["execution_timing"]
        hardware_scale = float(timing["hardware_velocity_scale"])
        contact_scale_max = float(timing.get(
            "contact_approach_velocity_scale_max", 1.0))
        hardware_limits = np.asarray(
            timing["hardware_joint_velocity_limits"], dtype=float).reshape(-1)
        if (not np.isfinite(hardware_scale) or hardware_scale <= 0.0
                or hardware_scale > 1.0):
            raise ValueError("hardware_velocity_scale must be in (0, 1]")
        if (not np.isfinite(contact_scale_max) or contact_scale_max <= 0.0
                or contact_scale_max > 1.0):
            raise ValueError(
                "contact_approach_velocity_scale_max must be in (0, 1]")
        contact_scale = min(hardware_scale, contact_scale_max)
        self.hardware_velocity_limits = hardware_limits*hardware_scale
        stage1, stage1_factor = retime_reference_to_velocity_limits(
            (th, qh, dqh, ddqh), hardware_limits, hardware_scale,
            "Home-to-PreGrasp")
        stage2, stage2_factor = retime_reference_to_velocity_limits(
            (tg, qg, dqg, ddqg), hardware_limits, contact_scale,
            "PreGrasp-to-Grasp")
        th, qh, dqh, ddqh = stage1
        tg, qg, dqg, ddqg = stage2
        rospy.loginfo(
            "reference hardware timing: Stage-1 velocity_scale=%.3f "
            "Stage-2 contact_scale=%.3f; factors=%.3f/%.3f",
            hardware_scale, contact_scale, stage1_factor, stage2_factor)
        if abs(np.median(np.diff(th))-np.median(np.diff(tg))) > 1.0e-12:
            raise ValueError("the two trajectory sample periods differ")
        errors = [np.max(np.abs(qh[-1]-qg[0])), np.max(np.abs(dqh[-1]-dqg[0])),
                  np.max(np.abs(ddqh[-1]-ddqg[0]))]
        tolerances = [self.p["pregrasp_join_position_tolerance"],
                      self.p["pregrasp_join_velocity_tolerance"],
                      self.p["pregrasp_join_acceleration_tolerance"]]
        if any(error > tolerance for error, tolerance in zip(errors, tolerances)):
            raise ValueError("PreGrasp q/dq/ddq discontinuity: {}".format(errors))
        if np.max(np.abs(dqh[-1])) > self.p["pregrasp_stationary_velocity_tolerance"]:
            raise ValueError("PreGrasp velocity is not stationary for FT tare")
        if np.max(np.abs(ddqh[-1])) > self.p["pregrasp_stationary_acceleration_tolerance"]:
            raise ValueError("PreGrasp acceleration is not stationary for FT tare")
        count = int(round(self.p["tare_duration"] / np.median(np.diff(th))))
        tare_time = th[-1] + np.arange(1, count+1)*np.median(np.diff(th))
        self.pregrasp_arrival = float(th[-1])
        self.nominal_grasp_start = self.pregrasp_arrival + count*np.median(np.diff(th))
        self.nominal_grasp_end = self.nominal_grasp_start + float(tg[-1])
        self.time = np.r_[th, tare_time, self.nominal_grasp_start+tg[1:]]
        self.q_ref = np.vstack((qh, np.tile(qh[-1], (count, 1)), qg[1:]))
        self.dq_ref = np.vstack((dqh, np.zeros((count, 12)), dqg[1:]))
        self.ddq_ref = np.vstack((ddqh, np.zeros((count, 12)), ddqg[1:]))
        self.ddq_max = np.maximum(
            float(self.p["acceleration_limit_peak_scale"])
            * np.max(np.abs(self.ddq_ref), axis=0),
            float(self.p["acceleration_limit_floor"])*np.ones(12))
        nominal = rm75_fk(self.cfg, qg[-1])
        self.left_nominal, self.right_nominal = nominal.TWorldLeftTCP, nominal.TWorldRightTCP

    def _build_blocks(self):
        alpha_force = math.exp(-2*math.pi*self.sensor["low_pass_cutoff_hz"]*self.period)
        self.left_ft = FTPreprocessor(alpha_force, self.sensor["normal_axis_sensor"],
                                      self.sensor["force_sign_left"])
        self.right_ft = FTPreprocessor(alpha_force, self.sensor["normal_axis_sensor"],
                                       self.sensor["force_sign_right"])
        detector_args = (self.p["touch_force_on"], self.p["touch_force_off"],
                         self.p["contact_confirm_time"], self.p["contact_lost_time"], self.period)
        self.left_contact = ContactDetector(*detector_args)
        self.right_contact = ContactDetector(*detector_args)
        adm = self.p["admittance"]
        self.admittance = GraspAdmittance(
            self.period, math.exp(-2*math.pi*adm["force_rate_cutoff_hz"]*self.period),
            adm["force_rate_gain"], adm["virtual_stiffness"],
            adm["delta_max"], adm["delta_velocity_max"],
            adm["settling_force_band"], adm["settling_velocity_gain"],
            adm["settling_hold_duration"])
        adaptive = dict(self.p["adaptive"])
        adaptive["mass_initial"], adaptive["damping_initial"] = adm["mass_initial"], adm["damping_initial"]
        adaptive["control_period"] = self.period
        self.identifier = AdaptiveAdmittanceIdentifier(adaptive)
        supervisor_params = dict(self.p)
        supervisor_params.update({
            "delta_max": adm["delta_max"],
            "delta_velocity_tolerance": adm["delta_velocity_tolerance"]})
        self.supervisor = GraspSupervisor(supervisor_params)
        reference_params = dict(self.p)
        reference_params.update(adm)
        # initial_grasp_control.m: vSearchMax=1.875*dSearchMax/T_search.
        reference_params["search_velocity_max"] = (
            1.875*float(self.p["extra_search_distance"])
            / float(self.p["search_duration"]))
        self.reference = GraspReferenceGenerator(
            reference_params, self.left_nominal, self.right_nominal)
        self.ka = np.diag(self.p["task_control"]["absolute_feedback_diagonal"])
        self.kr = np.diag(self.p["task_control"]["relative_feedback_diagonal"])
        self.velocity_limits = np.minimum(
            np.asarray(self.p["task_control"]["velocity_limits"]),
            self.hardware_velocity_limits)
        self.alpha_ddq = math.exp(
            -2*math.pi*self.p["acceleration_filter_cutoff_hz"]*self.period)
        transport = self.transport_p
        self.transport_reference = ObjectQuinticReference(
            transport["delta_position_columns"],
            transport["requested_segment_times"],
            transport["max_cartesian_speed"],
            transport["max_cartesian_acceleration"],
            loop=transport.get("loop", False),
            cycle_count=transport.get("cycle_count", 1))
        wn_r = np.asarray(transport["relative_natural_frequency"], dtype=float)
        zeta_r = np.asarray(transport["relative_damping_ratio"], dtype=float)
        wn_a = np.asarray(transport["absolute_natural_frequency"], dtype=float)
        zeta_a = np.asarray(transport["absolute_damping_ratio"], dtype=float)
        self.transport_coordinator = ClosedChainTransportCoordinator(
            np.diag(wn_r**2), np.diag(2.0*zeta_r*wn_r),
            transport["damping_relative"],
            np.diag(wn_a**2), np.diag(2.0*zeta_a*wn_a),
            transport["damping_absolute"], transport["null_space_gain"],
            transport["null_space_damping"])
        # initial_grasp_control.m computes both alphas with Ts_ctrl.  In ROS,
        # measured Jacobians can only be differentiated when a new joint-state
        # sample arrives; the physical driver updates them at about 50 Hz, not
        # at the 1 ms MuJoCo plant step.  The reference estimator below still
        # follows the 1 ms internal reference substeps.
        alpha_jdot = math.exp(-2*math.pi*transport["jdot_filter_cutoff_hz"]*self.period)
        alpha_relative = math.exp(
            -2*math.pi*transport["relative_acceleration_filter_cutoff_hz"]*self.period)
        self.jdot_estimator = JdotQdotEstimator(
            self.period, alpha_jdot)
        self.relative_acceleration_estimator = RelativeAccelerationEstimator(
            transport["plant_period"], alpha_relative)
        strict_limits = bool(transport.get('stop_on_joint_limit', False))
        self.transport_integrator = TransportStateIntegrator(
            transport["plant_period"],
            self.cfg.qPlanMin if strict_limits else self.cfg.qMin,
            self.cfg.qPlanMax if strict_limits else self.cfg.qMax,
            self.velocity_limits, self.ddq_max, stop_on_joint_limit=strict_limits)
        self.transport_baseline = TransportBaselineCapture()
        self.object_pose = _pose_from_xyz_rpy(
            transport["object_xyz_world"], transport["object_rpy_world"])
        scene = rospy.get_param('/visual_grasp/scene', {})
        if scene:
            self.object_pose = _pose_from_xyz_rpy(scene['xyz'], scene['rpy'])
        self.transport_substeps = int(round(self.period/float(transport["plant_period"])))
        self._reset_runtime()

    def _reset_runtime(self):
        self.left_ft.reset(); self.right_ft.reset()
        self.left_contact.reset(); self.right_contact.reset()
        self.supervisor.reset(); self.reference.reset(); self.identifier.reset()
        self.admittance.reset(0.0)
        self.takeover_latched = False
        self.previous_latched = False
        self.search_finished = False
        self.q_integrated = None
        self.dq_previous = np.zeros(12)
        self.ddq_filtered = np.zeros(12)
        self.delta = self.delta_dot = 0.0
        self.absolute_error = self.relative_error = 0.0
        self.grasp_enabled_previous = False
        # Simulink Unit Delay4/5 and Unit Delay8/9 initial conditions.
        self.supervisor_force_left = 0.0
        self.supervisor_force_right = 0.0
        self.adaptive_mass_delayed = float(self.p["admittance"]["mass_initial"])
        self.adaptive_damping_delayed = float(self.p["admittance"]["damping_initial"])
        self.transport_enabled_previous = False
        self.transport_time = 0.0
        self.transport_finished = False
        self.transport_pose_errors = (float('inf'), float('inf'))
        self.transport_joint_stamp = None
        self.external_tare_delay = 0.0
        self.consecutive_control_overruns = 0

    def _joint_callback(self, message):
        if len(message.velocity) != len(message.name):
            return
        try:
            q = reorder_joint_positions(message.name, message.position, self.cfg.jointNames)
            dq = reorder_joint_positions(message.name, message.velocity, self.cfg.jointNames)
        except Exception:
            return
        with self.lock:
            self.q, self.dq, self.joint_stamp = q, dq, rospy.Time.now()

    def _left_callback(self, message):
        with self.lock:
            self.left_raw, self.left_stamp = _wrench_vector(message), rospy.Time.now()

    def _right_callback(self, message):
        with self.lock:
            self.right_raw, self.right_stamp = _wrench_vector(message), rospy.Time.now()

    def _streaming_ready_callback(self, message):
        with self.lock:
            self.streaming_ready = bool(message.data)

    def _left_ready_callback(self, message):
        with self.lock:
            self.left_tare_ready = bool(message.data)

    def _right_ready_callback(self, message):
        with self.lock:
            self.right_tare_ready = bool(message.data)

    def _left_valid_callback(self, message):
        with self.lock:
            self.left_control_valid = bool(message.data)

    def _right_valid_callback(self, message):
        with self.lock:
            self.right_control_valid = bool(message.data)

    def _snapshot(self):
        with self.lock:
            if self.q is None or self.left_raw is None or self.right_raw is None:
                return None
            return (self.q.copy(), self.dq.copy(), self.joint_stamp,
                    self.left_raw.copy(), self.left_stamp,
                    self.right_raw.copy(), self.right_stamp,
                    self.left_tare_ready, self.right_tare_ready,
                    self.left_control_valid, self.right_control_valid)

    def _ready(self):
        snapshot = self._snapshot()
        if snapshot is None:
            return False, "waiting for joint and dual FT feedback"
        now = rospy.Time.now()
        if (now-snapshot[2]).to_sec() > float(self.p["ros"]["feedback_timeout"]):
            return False, "joint feedback is stale"
        force_timeout = float(self.sensor["message_timeout"])
        if any((now-stamp).to_sec() > force_timeout for stamp in
               (snapshot[4], snapshot[6])):
            return False, "left or right FT feedback is stale"
        error = float(np.max(np.abs(snapshot[0]-self.q_ref[0])))
        if error > self.p["initial_position_tolerance"]:
            return False, "reference start differs from measured q by {:.6f} rad".format(error)
        return True, "ready"

    def _start_service(self, _request):
        ready, message = self._ready()
        if not ready:
            return TriggerResponse(success=False, message=message)
        self._reset_runtime(); self.active = True
        self.execution_started = not self.require_streaming_ready
        self.start_stamp = (rospy.Time.now() if self.execution_started else None)
        self.complete_pub.publish(Bool(data=False))
        self.pregrasp_active_pub.publish(Bool(data=False))
        self.ft_mode_pub.publish(Int8(data=-1))
        self.transport_state_pub.publish(UInt8(data=0))
        self.transport_complete_pub.publish(Bool(data=False))
        return TriggerResponse(success=True, message="grasp sequence started")

    def _stop_service(self, _request):
        self.active = False
        return TriggerResponse(success=True, message="grasp streaming stopped; low-level hold takes over")

    def _task_velocity(self, q, left_desired, right_desired, left_velocity, right_velocity):
        relative, jr, left_actual, right_actual, ja, _ = dual_relative_kinematics(
            self.cfg.robot, q, self.cfg.leftEEName, self.cfg.rightEEName)
        relative_desired = np.linalg.solve(left_desired, right_desired)
        ea = pose_error_current_desired(left_actual, left_desired)
        er = relative_pose_error(relative, relative_desired)
        relative_velocity = relative_twist_from_absolute(
            left_desired, right_desired, left_velocity, right_velocity)
        dq = master_slave_coordinator(
            ja, jr, left_velocity-np.dot(self.ka, ea),
            relative_velocity-np.dot(self.kr, er), q,
            self.cfg.qPlanMin, self.cfg.qPlanMax,
            self.p["task_control"]["damping_absolute"],
            self.p["task_control"]["damping_relative"],
            self.p["task_control"]["null_space_gain"])
        ratio = float(np.max(np.abs(dq)/self.velocity_limits))
        if ratio > 1.0:
            dq = dq/ratio
        return dq, float(np.linalg.norm(ea)), float(np.linalg.norm(er))

    def _publish_reference(self, q, dq, ddq):
        point = JointTrajectoryPoint()
        point.positions = q.tolist(); point.velocities = dq.tolist()
        point.accelerations = ddq.tolist()
        self.reference_pub.publish(point)

    def _timer(self, _event):
        control_stamp = rospy.Time.now().to_sec()
        if self.last_control_cycle_stamp is not None:
            control_dt = control_stamp-self.last_control_cycle_stamp
            if control_dt > self.overrun_limit:
                self.consecutive_control_overruns += 1
                rospy.logwarn_throttle(
                    2.0,
                    "grasp control cycle overrun: %.4f s "
                    "(configured %.4f s, consecutive %d/%d)",
                    control_dt, self.period,
                    self.consecutive_control_overruns,
                    self.maximum_consecutive_overruns)
            else:
                self.consecutive_control_overruns = 0
        self.last_control_cycle_stamp = control_stamp
        if rospy.is_shutdown():
            return
        if not self.active:
            if self.auto_start:
                ready, _ = self._ready()
                if ready:
                    self._start_service(None); self.auto_start = False
            return
        if (self.consecutive_control_overruns
                >= self.maximum_consecutive_overruns):
            rospy.logerr(
                "grasp control stopped: %d consecutive scheduler overruns; "
                "the low-level stale-reference hold will take over",
                self.consecutive_control_overruns)
            self.active = False
            return
        if self.post_phase is not None:
            self.cycle_tick()
            return
        if not self.execution_started:
            # Hold the exact planned first state until both physical ServoJ
            # sessions acknowledge readiness. No trajectory clock runs here.
            self._publish_reference(
                self.q_ref[0], np.zeros(12), np.zeros(12))
            self.pregrasp_active_pub.publish(Bool(data=False))
            self.ft_mode_pub.publish(Int8(data=-1))
            with self.lock:
                ready = bool(self.streaming_ready)
            if ready:
                self.start_stamp = rospy.Time.now()
                self.execution_started = True
                rospy.loginfo(
                    "physical dual-arm streaming ready; grasp reference clock started")
            return
        try:
            snapshot = self._snapshot()
            if snapshot is None:
                raise RuntimeError("feedback disappeared")
            (q, dq, joint_stamp,
             left_raw, left_stamp, right_raw, right_stamp,
             left_tare_ready, right_tare_ready,
             left_control_valid, right_control_valid) = snapshot
            if self.require_streaming_ready:
                with self.lock:
                    driver_ready = bool(self.streaming_ready)
                if not driver_ready:
                    raise RuntimeError(
                        "physical dual-arm streaming readiness was lost")
            elapsed_wall = (rospy.Time.now()-self.start_stamp).to_sec()
            external_tare_ready = bool(
                left_tare_ready and right_tare_ready)
            external_control_valid = bool(
                left_control_valid and right_control_valid)
            external_control_ready = bool(
                external_tare_ready and external_control_valid)
            elapsed = elapsed_wall-self.external_tare_delay
            if (self.require_external_tare_ready
                    and elapsed >= self.nominal_grasp_start
                    and not external_control_ready):
                self.external_tare_delay += elapsed-self.nominal_grasp_start
                elapsed = self.nominal_grasp_start
            now = rospy.Time.now()
            if ((now-joint_stamp).to_sec()
                    > float(self.p["ros"]["feedback_timeout"])):
                raise RuntimeError("joint feedback timeout")
            force_timeout = float(self.sensor["message_timeout"])
            if any((now-stamp).to_sec() > force_timeout for stamp in
                   (left_stamp, right_stamp)):
                raise RuntimeError("left or right FT feedback timeout")
            q_nom, dq_nom, ddq_nom = interpolate_reference(
                self.time, self.q_ref, self.dq_ref, self.ddq_ref, elapsed)
            enabled = elapsed >= self.pregrasp_arrival
            stage_entry = enabled and not self.grasp_enabled_previous
            self.grasp_enabled_previous = enabled
            tare_enable = enabled and self.supervisor.state == GraspSupervisor.TARE
            if self.input_is_preprocessed:
                hps_sensor = self.sensor["hps_ft060e"]
                force_left = float(hps_sensor["force_sign_left"])*float(
                    np.dot(self.sensor["normal_axis_sensor"], left_raw[:3]))
                force_right = float(hps_sensor["force_sign_right"])*float(
                    np.dot(self.sensor["normal_axis_sensor"], right_raw[:3]))
            else:
                _, force_left = self.left_ft.step(left_raw, tare_enable, stage_entry)
                _, force_right = self.right_ft.step(right_raw, tare_enable, stage_entry)
            delayed_force_left = self.supervisor_force_left
            delayed_force_right = self.supervisor_force_right
            self.supervisor_force_left = force_left
            self.supervisor_force_right = force_right
            contact_enabled = elapsed >= self.nominal_grasp_start
            left_contact = self.left_contact.step(force_left, contact_enabled, stage_entry)
            right_contact = self.right_contact.step(force_right, contact_enabled, stage_entry)
            self.takeover_latched = bool(enabled and (
                left_contact or right_contact or elapsed >= self.nominal_grasp_end
                or self.takeover_latched))
            takeover_entry = self.takeover_latched and not self.previous_latched
            self.previous_latched = self.takeover_latched
            status = self.supervisor.step(
                enabled, left_contact, right_contact,
                delayed_force_left, delayed_force_right,
                self.takeover_latched, self.search_finished, self.delta,
                self.delta_dot, self.absolute_error, self.relative_error,
                external_control_ready if self.require_external_tare_ready else None)
            if not enabled:
                ft_mode = -1
            elif self.require_external_tare_ready:
                # As soon as both TARE estimators finish, expose frozen-bias
                # measurements.  The supervisor remains in state 0 until both
                # processors then report controlValid, preventing a one-cycle
                # invalid-wrench transition into contact search.
                ft_mode = 1 if external_tare_ready else 0
            else:
                ft_mode = 0 if status["state"] == 0 else 1
            self.pregrasp_active_pub.publish(Bool(data=enabled))
            self.ft_mode_pub.publish(Int8(data=ft_mode))
            if (self.require_external_tare_ready and status["state"] >= 1
                    and not external_control_valid):
                raise RuntimeError("left or right HPS-FT060E controlValid is false")
            adaptive_enabled = bool(self.p["adaptive"]["enabled"])
            if adaptive_enabled:
                mass, damping = (self.adaptive_mass_delayed,
                                 self.adaptive_damping_delayed)
            else:
                mass, damping = (float(self.p["admittance"]["mass_initial"]),
                                 float(self.p["admittance"]["damping_initial"]))
            self.delta, self.delta_dot, delta_ddot = self.admittance.step(
                status["state"] in (5, 6, 7), status["force_entry"],
                status["desired_force"], 0.5*(force_left+force_right), mass, damping,
                settling=status["state"] in (6, 7))
            # Simulink evaluates GraspAdmittance first, identifies the complete
            # [Me, Be, Ke] model from its current deltaDDot, then applies Md/Bd
            # through Unit Delay8/9 on the following 250 Hz cycle.
            identified_mass, identified_damping, theta = self.identifier.step(
                adaptive_identification_enabled(
                    adaptive_enabled, status["state"],
                    self.p["adaptive"].get("update_during_transport", False)),
                status["force_entry"],
                self.delta, self.delta_dot, delta_ddot,
                0.5*(force_left+force_right), status["preload"])
            if adaptive_enabled:
                self.adaptive_mass_delayed = identified_mass
                self.adaptive_damping_delayed = identified_damping
            fk = rm75_fk(self.cfg, q)
            targets = self.reference.step(
                self.takeover_latched, takeover_entry, status["state"],
                status["old_state"], status["force_entry"],
                fk.TWorldLeftTCP, fk.TWorldRightTCP, self.delta,
                self.delta_dot, force_left-force_right)
            left_desired, right_desired, left_velocity, right_velocity, self.search_finished = targets
            if not self.takeover_latched:
                command_q, command_dq, command_ddq = q_nom, dq_nom, ddq_nom
                self.q_integrated = q.copy()
                self.dq_previous = dq_nom.copy(); self.ddq_filtered[:] = 0.0
            else:
                dq_command, self.absolute_error, self.relative_error = self._task_velocity(
                    q, left_desired, right_desired, left_velocity, right_velocity)
                if takeover_entry or self.q_integrated is None:
                    self.q_integrated = q.copy(); command_ddq = np.zeros(12)
                    self.dq_previous = dq_command.copy(); self.ddq_filtered[:] = 0.0
                else:
                    self.q_integrated += self.period*dq_command
                    self.q_integrated = np.minimum(self.cfg.qPlanMax,
                                                   np.maximum(self.cfg.qPlanMin, self.q_integrated))
                    raw_ddq = (dq_command-self.dq_previous)/self.period
                    self.dq_previous = dq_command.copy()
                    self.ddq_filtered = ((1.0-self.alpha_ddq)*raw_ddq
                                         + self.alpha_ddq*self.ddq_filtered)
                    self.ddq_filtered = np.minimum(
                        self.ddq_max, np.maximum(-self.ddq_max, self.ddq_filtered))
                    command_ddq = self.ddq_filtered.copy()
                command_q, command_dq = self.q_integrated.copy(), dq_command
            transport_requested = bool(
                self.transport_p["enabled"] and self.hybrid_p["enabled"]
                and status["complete"] and not status["fault"])
            # Copy_of_rm75_joint_control.cpp LogicalOperator2: the closed-chain
            # force/position controller remains selected in state 7 unless the
            # supervisor faults.  Do not add a second force/pose latch here.
            transport_enabled = transport_requested
            transport_entry = transport_enabled and not self.transport_enabled_previous
            self.transport_enabled_previous = transport_enabled
            if transport_entry:
                self.transport_time = 0.0
            if transport_enabled:
                baseline = self.transport_baseline.step(
                    transport_entry, fk.TWorldLeftTCP, fk.TWorldRightTCP,
                    self.object_pose, self.delta)
                if transport_entry:
                    rospy.loginfo('Transport entry: q_deg=%s; fixed left_R=%s right_R=%s',
                                  np.degrees(q).tolist(), fk.TWorldLeftTCP[:3, :3].tolist(),
                                  fk.TWorldRightTCP[:3, :3].tolist())
                orientation_errors = check_transport_orientation(
                    fk.TWorldLeftTCP, fk.TWorldRightTCP,
                    baseline[0].dot(baseline[1]), baseline[0].dot(baseline[2]),
                    float(self.transport_p.get('maximum_orientation_drift_degrees', 180.)))
                rospy.loginfo_throttle(2., 'Transport tracking: left/right rotation_deg=%s; q_deg=%s' %
                                      (orientation_errors, np.degrees(q).tolist()))
                relative, jr, left_actual, right_actual, ja, _ = dual_relative_kinematics(
                    self.cfg.robot, q, self.cfg.leftEEName, self.cfg.rightEEName)
                va = np.dot(ja, dq); vr = np.dot(jr, dq)
                joint_sample_time = float(joint_stamp.to_sec())
                joint_sample_period = self.period
                joint_sample_update = True
                if transport_entry or self.transport_joint_stamp is None:
                    self.transport_joint_stamp = joint_sample_time
                elif joint_sample_time > self.transport_joint_stamp+1.0e-9:
                    joint_sample_period = joint_sample_time-self.transport_joint_stamp
                    self.transport_joint_stamp = joint_sample_time
                else:
                    # The 250 Hz controller commonly sees the same 50 Hz real
                    # joint-state sample five times.  Reprocessing it as a new
                    # 1 ms sample created the measured transport acceleration
                    # relay and is not equivalent to the Simulink plant.
                    joint_sample_update = False
                dja_qdot, djr_qdot = self.jdot_estimator.step(
                    ja, jr, dq, transport_enabled, transport_entry,
                    sample_period=joint_sample_period,
                    update=joint_sample_update)
                integrated = None
                plant_period = float(self.transport_p["plant_period"])
                for substep in range(self.transport_substeps):
                    sample_time = (0.0 if transport_entry else
                                   self.transport_time+substep*plant_period)
                    (object_desired, object_twist, object_acceleration,
                     move_finished) = self.transport_reference.step(
                         sample_time, baseline[0])
                    targets = transport_grasp_target(
                        object_desired, object_twist, object_acceleration,
                        baseline[1], baseline[2], self.delta, baseline[4],
                        self.delta_dot, delta_ddot)
                    (left_transport, right_transport, left_twist, right_twist,
                     left_acceleration, _) = targets
                    relative_desired = np.linalg.solve(
                        left_transport, right_transport)
                    ea_transport = pose_error_current_desired(
                        left_actual, left_transport)
                    er_transport = relative_pose_error(
                        relative, relative_desired)
                    vr_desired = relative_twist_from_absolute(
                        left_transport, right_transport, left_twist, right_twist)
                    ar_desired = self.relative_acceleration_estimator.step(
                        vr_desired, transport_enabled, transport_entry)
                    transport_result = self.transport_coordinator.step(
                        transport_enabled, jr, ja, er_transport, ea_transport,
                        vr, vr_desired, ar_desired, va, left_twist,
                        left_acceleration, djr_qdot, dja_qdot, q, dq,
                        self.cfg.qMin, self.cfg.qMax)
                    ramp = activation_scale(
                        self.transport_time+substep*plant_period,
                        self.transport_p.get("activation_ramp_duration", 0.0))
                    integrated = self.transport_integrator.step(
                        ramp*transport_result[0], q, dq, command_q, command_dq,
                        command_ddq, transport_enabled,
                        transport_entry)
                command_q, command_dq, command_ddq = integrated[:3]
                self.transport_finished = bool(move_finished)
                self.transport_pose_errors = (float(np.linalg.norm(ea_transport)), float(np.linalg.norm(er_transport)))
                self.transport_time = (plant_period if transport_entry else
                                       self.transport_time+self.period)
                self.transport_state_pub.publish(
                    UInt8(data=2 if self.transport_finished else 1))
                self.transport_complete_pub.publish(Bool(data=self.transport_finished))
                self.transport_diag_pub.publish(Float64MultiArray(data=[
                    self.transport_time, float(np.linalg.norm(ea_transport)),
                    float(np.linalg.norm(er_transport)), transport_result[3],
                    transport_result[4], 1.0 if integrated[3] else 0.0,
                    force_left, force_right, status["desired_force"],
                    self.delta, self.delta_dot, delta_ddot]))
            else:
                self.transport_baseline.step(
                    False, fk.TWorldLeftTCP, fk.TWorldRightTCP,
                    self.object_pose, self.delta)
                self.relative_acceleration_estimator.step(np.zeros(6), False, False)
                kinematics = dual_relative_kinematics(
                    self.cfg.robot, q, self.cfg.leftEEName, self.cfg.rightEEName)
                self.jdot_estimator.step(kinematics[4], kinematics[1], dq, False, False)
                self.transport_joint_stamp = None
                self.transport_integrator.step(
                    np.zeros(12), q, dq, command_q, command_dq, command_ddq,
                    False, False)
                self.transport_state_pub.publish(UInt8(data=0))
                self.transport_complete_pub.publish(Bool(data=False))
            self._publish_reference(command_q, command_dq, command_ddq)
            self.state_pub.publish(UInt8(data=int(status["state"])))
            self.complete_pub.publish(Bool(data=bool(status["complete"])))
            self.diag_pub.publish(Float64MultiArray(data=[
                force_left, force_right, status["desired_force"], self.delta,
                self.delta_dot, mass, damping, theta[1], theta[2],
                self.absolute_error, self.relative_error,
                status["stable_time"], self.p["force_tolerance"],
                status["force_error"],
                1.0 if status["force_within_tolerance"] else 0.0,
                1.0 if status["balance_within_tolerance"] else 0.0,
                1.0 if status["velocity_within_tolerance"] else 0.0,
                1.0 if status["pose_within_tolerance"] else 0.0]))
            if status["fault"]:
                rospy.logerr(
                    "grasp supervisor entered FAULT(99): %s; "
                    "left_force=%.3f N right_force=%.3f N "
                    "search_finished=%s delta=%.6f m delta_dot=%.6f m/s",
                    status.get("fault_reason", "unspecified"),
                    force_left, force_right, self.search_finished,
                    self.delta, self.delta_dot)
                self.active = False
        except Exception as exception:
            if rospy.is_shutdown():
                return
            rospy.logerr("grasp controller exception: %s\n%s",
                         exception, traceback.format_exc())
            self.post_fault = str(exception)
            self.auto_start = False
            self.active = False


def main():
    rospy.init_node("dual_elfin03_grasp_controller", anonymous=False)
    DualElfin03GraspController()
    rospy.spin()


if __name__ == "__main__":
    main()
