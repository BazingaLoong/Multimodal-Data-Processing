"""标注前时间对齐、裁减、平滑和双动作空间预处理测试。"""

from __future__ import annotations

import unittest

import numpy as np

from embodied_pipeline.algorithms.action_smoothing import smooth_actions_ema
from embodied_pipeline.algorithms.action_space_transform import (
    build_dual_action_space,
    load_urdf_chain,
)
from embodied_pipeline.algorithms.invalid_segment_crop import build_valid_segments
from embodied_pipeline.algorithms.timestamp_alignment import align_time_series


class TimestampAlignmentTests(unittest.TestCase):
    """验证最低模态频率、信号语义、时钟映射和禁止外推。"""

    def test_lowest_required_frequency_becomes_target_rate(self) -> None:
        """10 Hz 与 20 Hz 必需流应对齐到较低的 10 Hz 时间轴。"""
        report = align_time_series(
            {
                "joint": {
                    "timestamps_ns": [0, 100_000_000, 200_000_000],
                    "values": [[0.0], [1.0], [2.0]],
                    "signal_type": "continuous",
                },
                "camera": {
                    "timestamps_ns": [0, 50_000_000, 100_000_000, 150_000_000, 200_000_000],
                    "values": np.arange(5)[:, None],
                    "signal_type": "image",
                },
            }
        )
        self.assertAlmostEqual(report["target_hz"], 10.0)
        np.testing.assert_array_equal(report["timeline_ns"], [0, 100_000_000, 200_000_000])
        self.assertEqual(report["frequency_source"], "lowest_required_stream")

    def test_action_uses_zero_order_hold_without_future_leakage(self) -> None:
        """目标点位于两条命令之间时，只能保持过去动作，不能读取未来动作。"""
        report = align_time_series(
            {
                "action": {
                    "timestamps_ns": [0, 1_000_000_000],
                    "values": [[1.0], [9.0]],
                    "signal_type": "action",
                    "max_hold_ns": 600_000_000,
                }
            },
            target_hz=2.0,
        )
        middle = report["streams"]["action"]
        self.assertEqual(float(middle["values"][1][0]), 1.0)
        self.assertTrue(middle["held_mask"][1])
        self.assertEqual(middle["source_indices"][1], [0])

    def test_quaternion_uses_slerp(self) -> None:
        """四元数中点应保持单位范数并得到绕 Z 轴约 90 度的旋转。"""
        report = align_time_series(
            {
                "orientation": {
                    "timestamps_ns": [0, 1_000_000_000],
                    "values": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]],
                    "signal_type": "quaternion",
                    "max_source_delta_ns": 600_000_000,
                }
            },
            target_hz=2.0,
        )
        middle = report["streams"]["orientation"]["values"][1]
        self.assertAlmostEqual(float(np.linalg.norm(middle)), 1.0)
        np.testing.assert_allclose(np.abs(middle), [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-8)


class ActionSmoothingTests(unittest.TestCase):
    """验证因果 EMA 不跨片段且不修改离散夹爪。"""

    def test_ema_resets_at_segment_boundary(self) -> None:
        """新有效片段首动作必须用自身初始化，不能继承上一片段状态。"""
        report = smooth_actions_ema(
            [[0.0], [1.0], [1.0]],
            alpha=0.5,
            segment_ids=[0, 0, 1],
        )
        np.testing.assert_allclose(report["actions"][:, 0], [0.0, 0.5, 1.0])

    def test_discrete_gripper_is_not_smoothed(self) -> None:
        """夹爪开关属于离散动作，EMA 只能作用于连续关节维度。"""
        report = smooth_actions_ema(
            [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]],
            alpha=0.5,
            discrete_indices=[1],
        )
        np.testing.assert_allclose(report["actions"][:, 0], [0.0, 0.5, 0.75])
        np.testing.assert_allclose(report["actions"][:, 1], [0.0, 1.0, 0.0])

    def test_continuous_joint_wrap_does_not_average_through_zero(self) -> None:
        """连续关节跨越 +pi/-pi 时应沿最短方向平滑。"""
        report = smooth_actions_ema(
            [[3.1], [-3.1]],
            alpha=0.5,
            continuous_indices=[0],
        )
        self.assertGreater(report["actions"][1, 0], 3.1)


class InvalidSegmentCropTests(unittest.TestCase):
    """验证严重度门槛、200 ms padding 和独立片段编号。"""

    def test_serious_event_is_padded_and_segments_remain_separate(self) -> None:
        """1 秒处异常应裁掉 0.8~1.2 秒，且左右区间不得拼接。"""
        timestamps = np.arange(21, dtype=np.int64) * 100_000_000
        report = build_valid_segments(
            timestamps,
            [
                {
                    "type": "collision",
                    "level": 2,
                    "start_time_ns": 1_000_000_000,
                    "end_time_ns": 1_000_000_000,
                }
            ],
            min_valid_duration_sec=0.5,
        )
        self.assertTrue(np.all(report["segment_ids"][8:13] == -1))
        self.assertEqual(len(report["segments"]), 2)
        self.assertEqual(report["segments"][0]["end_index"], 7)
        self.assertEqual(report["segments"][1]["start_index"], 13)

    def test_warning_event_is_ignored_by_default(self) -> None:
        """一级预警不应在默认二级裁减门槛下删除样本。"""
        report = build_valid_segments(
            [0, 100_000_000, 200_000_000],
            [{"severity": "warning", "start_index": 1, "end_index": 1}],
            min_valid_duration_sec=0,
        )
        self.assertEqual(report["cropped_sample_count"], 0)
        self.assertEqual(report["ignored_event_count"], 1)


URDF = """
<robot name="two_link">
  <link name="base_link"/>
  <link name="link1"/>
  <link name="link2"/>
  <link name="tool0"/>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.141592653589793" upper="3.141592653589793" velocity="2" effort="10"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="1 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.141592653589793" upper="3.141592653589793" velocity="2" effort="10"/>
  </joint>
  <joint name="tool_fixed" type="fixed">
    <parent link="link2"/><child link="tool0"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
  </joint>
</robot>
"""


class ActionSpaceTransformTests(unittest.TestCase):
    """验证 URDF 关节顺序、FK 双空间转换和物理范围归一化。"""

    def test_urdf_chain_order_overrides_source_column_order(self) -> None:
        """源列顺序相反时仍应按 base 到末端链顺序输出 joint1、joint2。"""
        model = load_urdf_chain(URDF, base_link="base_link", end_effector_link="tool0")
        report = build_dual_action_space(
            model,
            joint_states=[[0.0, 0.0]],
            action_values=[[0.0, np.pi / 2]],
            source_joint_names=["joint2", "joint1"],
            source_representation="joint_position",
            control_dt_sec=0.1,
            gripper_values=[0.5],
            joint_delta_scales=[np.pi, np.pi],
            ee_delta_scales=[2.0, 2.0, 2.0, np.pi, np.pi, np.pi],
            gripper_limits=(0.0, 1.0),
        )
        self.assertEqual(report["joint_names"], ["joint1", "joint2"])
        np.testing.assert_allclose(report["joint_delta_action"], [[np.pi / 2, 0.0, 0.5]])
        np.testing.assert_allclose(report["ee_delta_pose_action"][0, :3], [-2.0, 2.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(report["ee_delta_pose_action"][0, 3:6], [0.0, 0.0, np.pi / 2], atol=1e-8)
        np.testing.assert_allclose(report["normalized"]["joint_delta_action"], [[0.5, 0.0, 0.0]])
        np.testing.assert_allclose(report["normalized"]["ee_delta_pose_action"], [[-1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0]], atol=1e-8)

    def test_end_effector_to_joint_requires_external_ik(self) -> None:
        """没有 IK 时必须明确拒绝末端到关节的反向转换。"""
        model = load_urdf_chain(URDF, base_link="base_link", end_effector_link="tool0")
        with self.assertRaisesRegex(ValueError, "IK"):
            build_dual_action_space(
                model,
                joint_states=[[0.0, 0.0]],
                action_values=[[0.0, 0.0]],
                source_joint_names=["joint1", "joint2"],
                source_representation="ee_delta_pose",
                control_dt_sec=0.1,
                normalize=False,
            )


if __name__ == "__main__":
    unittest.main()
