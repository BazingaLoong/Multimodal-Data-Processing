"""动作安全四个独立算法脚本的行为测试。"""

from __future__ import annotations

import json
import unittest

import numpy as np

from embodied_pipeline.algorithms.action_discontinuity import detect_action_discontinuities
from embodied_pipeline.algorithms.collision_severity import detect_collision_severity
from embodied_pipeline.algorithms.joint_limit import detect_joint_limits
from embodied_pipeline.algorithms.singularity import detect_singularities


class ActionDiscontinuityTests(unittest.TestCase):
    """验证动作差分使用真实 dt，并正确处理连续关节回绕。"""

    def test_variable_dt_constant_velocity_is_not_a_jump(self) -> None:
        """不等间隔采样下的匀速运动不应产生伪加速度事件。"""
        timestamps = np.array([0, 100_000_000, 300_000_000, 600_000_000])
        actions = (timestamps.astype(np.float64) / 1e9)[:, None]
        report = detect_action_discontinuities(
            timestamps,
            actions,
            channel_names=["joint_1"],
            step_limits=[1.0],
            first_derivative_limits=[2.0],
            second_derivative_limits=[1.0],
            third_derivative_limits=[1.0],
        )
        self.assertTrue(report["valid"])
        self.assertEqual(report["event_count"], 0)

    def test_position_step_reports_exact_peak(self) -> None:
        """单关节位置阶跃应定位到发生阶跃的原始采样索引。"""
        report = detect_action_discontinuities(
            [0, 100_000_000, 200_000_000],
            [[0.0], [0.1], [2.1]],
            channel_names=["joint_1"],
            step_limits=[1.0],
            min_consecutive_samples=2,
        )
        self.assertFalse(report["valid"])
        self.assertEqual(report["severity"], "critical")
        self.assertEqual(report["events"][0]["peak_index"], 2)
        self.assertEqual(report["events"][0]["channel_name"], "joint_1")
        self.assertEqual(report["sample_peak_ratios"], [0.0, 0.1, 2.0])

    def test_continuous_joint_wrap_is_unwrapped_before_difference(self) -> None:
        """从 +pi 到 -pi 的编码回绕不应被当作真实位置跳变。"""
        report = detect_action_discontinuities(
            [0, 100_000_000, 200_000_000, 300_000_000],
            [[3.0], [3.1], [-3.08], [-3.0]],
            continuous_indices=[0],
            step_limits=[0.3],
        )
        self.assertEqual(report["event_count"], 0)


class JointLimitTests(unittest.TestCase):
    """验证软限位、预测越限、硬限位和连续关节处理。"""

    def test_soft_and_hard_position_limits_have_different_levels(self) -> None:
        """进入软限位只预警，实际越过硬限位必须为关键事件。"""
        warning = detect_joint_limits(
            [0],
            [[0.95]],
            lower_limits=[-1.0],
            upper_limits=[1.0],
            prediction_horizon_sec=0,
        )
        critical = detect_joint_limits(
            [0],
            [[1.01]],
            lower_limits=[-1.0],
            upper_limits=[1.0],
            prediction_horizon_sec=0,
        )
        self.assertEqual(warning["severity"], "warning")
        self.assertEqual(critical["severity"], "critical")
        self.assertIn("hard_position_limit", critical["events"][0]["reasons"])

    def test_prediction_detects_future_limit_crossing(self) -> None:
        """当前仍在范围内但短时外推越限时，应产生二级预测事件。"""
        report = detect_joint_limits(
            [0, 1_000_000_000],
            [[0.7], [0.8]],
            lower_limits=[-1.0],
            upper_limits=[1.0],
            joint_velocities=[[0.5], [0.5]],
            joint_accelerations=[[0.0], [0.0]],
            prediction_horizon_sec=0.5,
        )
        self.assertEqual(report["severity"], "serious")
        self.assertIn("predicted_position_limit", report["events"][0]["reasons"])

    def test_continuous_joint_wrap_does_not_create_velocity_violation(self) -> None:
        """连续关节相位展开应同时作用于派生速度。"""
        report = detect_joint_limits(
            [0, 100_000_000],
            [[3.13], [-3.13]],
            lower_limits=[-np.inf],
            upper_limits=[np.inf],
            continuous_indices=[0],
            velocity_limits=[1.0],
            prediction_horizon_sec=0,
        )
        self.assertEqual(report["event_count"], 0)


class SingularityTests(unittest.TestCase):
    """验证接近奇点、降秩和 JSON 输出约束。"""

    def test_near_singular_and_rank_deficient_samples_are_graded(self) -> None:
        """小奇异值应为严重事件，实际降秩应升级为关键事件。"""
        jacobians = np.array(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[1.0, 0.0], [0.0, 0.04]],
                [[1.0, 0.0], [0.0, 0.0]],
            ]
        )
        report = detect_singularities(
            [0, 100_000_000, 200_000_000],
            jacobians,
            linear_rows=(),
            sigma_warning=0.1,
            sigma_serious=0.05,
            sigma_critical=0.01,
        )
        self.assertEqual(report["severity"], "critical")
        self.assertEqual(report["events"][0]["start_index"], 1)
        self.assertIn("rank_deficiency", report["events"][0]["reasons"])
        # 严禁报告中出现非标准 JSON 的 Infinity 或 NaN。
        json.dumps(report, allow_nan=False)

    def test_missing_jacobian_is_unavailable_instead_of_normal_pass(self) -> None:
        """缺失机器人 Jacobian 时必须明确标记不可检测。"""
        report = detect_singularities([0, 100_000_000], None)
        self.assertFalse(report["checkable"])
        self.assertEqual(report["unavailable_reason"], "jacobian_missing")


class CollisionSeverityTests(unittest.TestCase):
    """验证碰撞证据融合、去抖和确认状态。"""

    def test_single_force_warning_is_filtered_as_noise(self) -> None:
        """只有一个采样点的一级力预警应被去抖过滤。"""
        report = detect_collision_severity(
            [0, 100_000_000, 200_000_000],
            force_values_n=[0.0, 20.0, 0.0],
            force_warning_n=10.0,
            force_critical_n=30.0,
            min_warning_samples=2,
        )
        self.assertEqual(report["event_count"], 0)

    def test_contact_and_critical_force_confirm_collision(self) -> None:
        """直接接触与关键力同时出现时，应输出已确认三级碰撞。"""
        report = detect_collision_severity(
            [0, 100_000_000],
            contact_flags=[False, True],
            force_values_n=[0.0, 40.0],
            force_warning_n=10.0,
            force_critical_n=30.0,
        )
        event = report["events"][0]
        self.assertEqual(event["severity"], "critical")
        self.assertTrue(event["confirmed"])
        self.assertEqual(event["type"], "collision")

    def test_two_indirect_signals_are_serious_but_not_confirmed(self) -> None:
        """两类间接证据可升级风险，但不能冒充直接碰撞确认。"""
        report = detect_collision_severity(
            [0, 100_000_000],
            torque_residuals=[[0.0], [0.9]],
            torque_residual_limits=[1.0],
            tracking_errors=[[0.0], [0.9]],
            tracking_error_limits=[1.0],
        )
        event = report["events"][0]
        self.assertEqual(event["severity"], "serious")
        self.assertFalse(event["confirmed"])
        self.assertEqual(event["type"], "collision_suspected")

    def test_action_detector_ratios_can_feed_collision_detector(self) -> None:
        """动作算子的逐帧峰值比值应能直接作为碰撞辅助证据输入。"""
        action_report = detect_action_discontinuities(
            [0, 100_000_000],
            [[0.0], [2.0]],
            step_limits=[1.0],
        )
        collision_report = detect_collision_severity(
            [0, 100_000_000],
            motion_discontinuity_ratios=action_report["sample_peak_ratios"],
            min_warning_samples=1,
        )
        self.assertEqual(collision_report["events"][0]["type"], "collision_suspected")
        self.assertFalse(collision_report["events"][0]["confirmed"])


if __name__ == "__main__":
    unittest.main()
