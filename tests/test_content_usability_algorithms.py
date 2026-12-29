"""数据内容可用性三个独立算法脚本的行为测试。"""

from __future__ import annotations

import json
import unittest

import numpy as np

from embodied_pipeline.algorithms.idle_interval import detect_idle_intervals
from embodied_pipeline.algorithms.invalid_image_filter import (
    analyze_image_usability,
    filter_invalid_images,
)
from embodied_pipeline.algorithms.multiview_alignment import detect_multiview_alignment


class InvalidImageFilterTests(unittest.TestCase):
    """验证纹理图像保留、空白图像过滤和坏像素报告。"""

    def test_textured_image_passes_and_uniform_images_are_filtered(self) -> None:
        """正常纹理应保留，全黑和均匀灰图应给出明确过滤原因。"""
        checker = ((np.indices((64, 64)).sum(axis=0) % 2) * 210 + 20).astype(np.uint8)
        black = np.zeros((64, 64), dtype=np.uint8)
        gray = np.full((64, 64), 127, dtype=np.uint8)

        report = filter_invalid_images([checker, black, gray])

        self.assertEqual(report["valid_indices"], [0])
        self.assertEqual(report["invalid_indices"], [1, 2])
        self.assertIn("max_dark_ratio", report["images"][1]["reasons"])
        self.assertIn("min_contrast_std", report["images"][2]["reasons"])
        self.assertIn("min_entropy_bits", report["images"][2]["reasons"])

    def test_nonfinite_pixels_are_reported_without_nonstandard_json(self) -> None:
        """浮点图像坏像素比例超限时应过滤，报告中不得包含 NaN。"""
        image = np.array([[0.0, 1.0], [np.nan, 0.5]], dtype=np.float32)
        report = analyze_image_usability(
            image,
            min_width=1,
            min_height=1,
            min_finite_ratio=0.9,
            min_contrast_std=0,
            min_entropy_bits=0,
            min_gradient_sharpness=0,
        )
        self.assertFalse(report["valid"])
        self.assertIn("min_finite_ratio", report["reasons"])
        json.dumps(report, allow_nan=False)

    def test_unsupported_shape_is_a_critical_invalid_image(self) -> None:
        """无法解释的通道数属于结构性无效内容，而不是算法异常。"""
        report = analyze_image_usability(np.zeros((32, 32, 2), dtype=np.uint8))
        self.assertEqual(report["severity"], "critical")
        self.assertEqual(report["reasons"], ["unsupported_shape"])


def _project(matrix: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    """测试辅助函数：把三维点投影为像素坐标。"""
    homogeneous = np.column_stack([points_xyz, np.ones(len(points_xyz))])
    projected = (matrix @ homogeneous.T).T
    return projected[:, :2] / projected[:, 2:3]


class MultiviewAlignmentTests(unittest.TestCase):
    """验证 DLT 三角化、重投影误差和时间同步前置条件。"""

    def setUp(self) -> None:
        """构造两台已知内外参的针孔相机和八个空间点。"""
        self.left = np.array(
            [[100.0, 0.0, 0.0, 0.0], [0.0, 100.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        )
        self.right = np.array(
            [[100.0, 0.0, 0.0, -100.0], [0.0, 100.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        )
        self.points = np.array(
            [
                [-1.0, -0.5, 4.0],
                [-0.5, 0.2, 4.5],
                [0.0, -0.2, 5.0],
                [0.5, 0.4, 5.5],
                [1.0, -0.4, 6.0],
                [1.5, 0.1, 6.5],
                [2.0, 0.5, 7.0],
                [2.5, -0.1, 7.5],
            ]
        )

    def test_ideal_correspondences_are_aligned(self) -> None:
        """由同一批空间点生成的匹配坐标应得到接近零重投影误差。"""
        report = detect_multiview_alignment(
            {"left": self.left, "right": self.right},
            {"left": _project(self.left, self.points), "right": _project(self.right, self.points)},
            camera_timestamps_ns={"left": 1_000_000_000, "right": 1_005_000_000},
            min_correspondences=4,
        )
        self.assertTrue(report["valid"])
        self.assertEqual(report["status"], "aligned")
        self.assertLess(report["metrics"]["p95_reprojection_error_px"], 1e-8)

    def test_epipolar_inconsistent_matches_are_misaligned(self) -> None:
        """破坏右相机纵向坐标后，重投影一致性检查必须失败。"""
        right_points = _project(self.right, self.points)
        right_points[:, 1] += 10.0
        report = detect_multiview_alignment(
            {"left": self.left, "right": self.right},
            {"left": _project(self.left, self.points), "right": right_points},
            min_correspondences=4,
        )
        self.assertFalse(report["valid"])
        self.assertEqual(report["status"], "misaligned")
        self.assertFalse(report["checks"]["all_cameras_aligned"])

    def test_time_mismatch_fails_even_when_geometry_is_correct(self) -> None:
        """运动场景中不同步观测不能作为可靠空间对齐样本。"""
        report = detect_multiview_alignment(
            {"left": self.left, "right": self.right},
            {"left": _project(self.left, self.points), "right": _project(self.right, self.points)},
            camera_timestamps_ns={"left": 0, "right": 50_000_000},
            max_sync_delta_ns=20_000_000,
            min_correspondences=4,
        )
        self.assertFalse(report["valid"])
        self.assertFalse(report["checks"]["temporal_sync"])

    def test_missing_calibration_is_explicitly_unavailable(self) -> None:
        """缺少投影矩阵时不能返回伪造的对齐通过结论。"""
        report = detect_multiview_alignment(None, None)
        self.assertFalse(report["checkable"])
        self.assertEqual(report["unavailable_reason"], "projection_matrices_missing")


class IdleIntervalTests(unittest.TestCase):
    """验证持续发呆、上下文确认、允许等待和采样缺口切段。"""

    def test_sustained_no_progress_is_confirmed_and_graded(self) -> None:
        """任务激活且持续静止四秒时，应产生二级已确认发呆事件。"""
        timestamps = np.arange(6, dtype=np.int64) * 1_000_000_000
        report = detect_idle_intervals(
            timestamps,
            joint_positions=np.zeros((6, 2)),
            progress_values=np.zeros(6),
            task_active_mask=np.ones(6, dtype=bool),
            min_idle_duration_sec=2,
            serious_duration_sec=4,
            critical_duration_sec=8,
            max_sample_gap_sec=1.1,
        )
        event = report["events"][0]
        self.assertEqual(event["type"], "idle_confirmed")
        self.assertEqual(event["severity"], "serious")
        self.assertEqual(event["duration_sec"], 4.0)

    def test_visual_change_prevents_idle_classification(self) -> None:
        """机器人静止但视觉持续变化时，不应判成发呆。"""
        timestamps = np.arange(6, dtype=np.int64) * 1_000_000_000
        report = detect_idle_intervals(
            timestamps,
            joint_positions=np.zeros((6, 1)),
            visual_change_scores=np.full(6, 0.2),
            visual_change_threshold=0.01,
            max_sample_gap_sec=1.1,
        )
        self.assertEqual(report["event_count"], 0)

    def test_allowed_wait_and_large_gap_are_not_counted_as_idle(self) -> None:
        """允许等待以及跨采集缺口的静止时间都必须被排除。"""
        waiting = detect_idle_intervals(
            np.arange(6, dtype=np.int64) * 1_000_000_000,
            joint_positions=np.zeros((6, 1)),
            allowed_wait_mask=np.ones(6, dtype=bool),
            max_sample_gap_sec=1.1,
        )
        split = detect_idle_intervals(
            [0, 1_000_000_000, 2_000_000_000, 10_000_000_000, 11_000_000_000, 12_000_000_000],
            joint_positions=np.zeros((6, 1)),
            min_idle_duration_sec=3,
            serious_duration_sec=5,
            critical_duration_sec=10,
            max_sample_gap_sec=1.1,
        )
        self.assertEqual(waiting["event_count"], 0)
        self.assertEqual(split["event_count"], 0)

    def test_missing_joint_motion_signal_is_unavailable(self) -> None:
        """没有机器人运动信号时不能只凭图像静止断言发呆。"""
        report = detect_idle_intervals([0, 1_000_000_000], visual_change_scores=[0.0, 0.0])
        self.assertFalse(report["checkable"])
        self.assertEqual(report["unavailable_reason"], "joint_motion_signal_missing")


if __name__ == "__main__":
    unittest.main()
