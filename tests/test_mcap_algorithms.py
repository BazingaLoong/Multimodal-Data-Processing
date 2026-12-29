"""验证拆分后的五个 MCAP 算子可以脱离 CLI 独立调用。"""

from __future__ import annotations

import unittest
from collections import Counter

from embodied_pipeline.algorithms.crc_validation import build_crc_report
from embodied_pipeline.algorithms.effective_duration import (
    add_effective_interval,
    finalize_duration,
)
from embodied_pipeline.algorithms.frame_loss import (
    classify_sequence_delta,
    estimate_timestamp_loss,
)
from embodied_pipeline.algorithms.timestamp_rollback import classify_timestamp_delta
from embodied_pipeline.algorithms.topic_integrity import build_topic_integrity_report


class McapAlgorithmModuleTests(unittest.TestCase):
    """对每个独立算法脚本执行最小行为验证。"""

    def test_timestamp_rollback_operator(self) -> None:
        """回退算子应区分正式回退、容差内抖动、重复和正向时间。"""
        self.assertEqual(classify_timestamp_delta(-2, 1), "rollback")
        self.assertEqual(classify_timestamp_delta(-1, 1), "minor_backtrack")
        self.assertEqual(classify_timestamp_delta(0, 1), "duplicate")
        self.assertEqual(classify_timestamp_delta(1, 1), "forward")

    def test_effective_duration_operator(self) -> None:
        """时长算子只累计阈值内正向间隔，并用长 gap 切段。"""
        state = {
            "effective_duration_ns": 0,
            "current_segment_duration_ns": 0,
            "longest_continuous_duration_ns": 0,
            "segment_count": 1,
        }
        self.assertEqual(add_effective_interval(state, 100, 200), "duration")
        self.assertEqual(add_effective_interval(state, 300, 200), "gap")
        finalize_duration(state)
        self.assertEqual(state["effective_duration_ns"], 100)
        self.assertEqual(state["longest_continuous_duration_ns"], 100)

    def test_frame_loss_operator(self) -> None:
        """丢帧算子应同时支持 sequence 精确检测和频率间隔估算。"""
        self.assertEqual(classify_sequence_delta(1, 3), ("gap", 1))
        self.assertEqual(estimate_timestamp_loss(300_000_000, 10, 0.5), 2)

    def test_crc_report_operator(self) -> None:
        """全部 chunk 携带 CRC 时应标记消息数据已受保护。"""
        report = build_crc_report(
            {
                "chunk_count": 2,
                "chunk_crc_count": 2,
                "data_section_crc_present": False,
            },
            valid=True,
            error=None,
            require_crc=True,
        )
        self.assertTrue(report["data_protected"])
        self.assertEqual(report["coverage"], "all_chunks")

    def test_topic_integrity_operator(self) -> None:
        """完整性算子应独立识别空 topic 和非预期 topic。"""
        report = build_topic_integrity_report(
            {"/camera", "/imu"},
            {"/camera", "/imu", "/debug"},
            Counter({"/camera": 10, "/debug": 1}),
            strict=True,
        )
        self.assertEqual(report["missing_topics"], ["/imu"])
        self.assertEqual(report["empty_topics"], ["/imu"])
        self.assertEqual(report["unexpected_topics"], ["/debug"])
        self.assertFalse(report["valid"])


if __name__ == "__main__":
    unittest.main()
