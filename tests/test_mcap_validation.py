"""MCAP 时间有效性检测的行为测试。

测试分为两层：纯算法测试直接输入 ``(topic, timestamp_ns)``，用于精确覆盖边界；
集成测试通过官方 Writer 生成压缩分块且带索引的 MCAP，验证读取器没有在检测前
按时间排序，从而确保真实 rosbag2 常见文件结构下仍能发现回退。
"""

from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from mcap.writer import CompressionType, Writer

from embodied_pipeline.mcap_validation import analyze_timestamps, main, validate_mcap


class McapValidationTests(unittest.TestCase):
    """验证回退、有效时长、关键 topic 约束和 CLI 返回码。"""

    def test_detects_per_topic_rollback_and_excludes_large_gaps(self) -> None:
        """回退和超长 gap 应切段且不计时，不同 topic 不能互相比较。"""
        second = 1_000_000_000
        # /camera 的有效区间为 0→1、1→2、1.5→2.5，共 3 秒；
        # 2→1.5 是回退，2.5→10 超过 2 秒 gap，二者均不计入有效时长。
        report = analyze_timestamps(
            [
                ("/camera", 0),
                ("/joint_states", 0),
                ("/camera", second),
                ("/joint_states", second),
                ("/camera", 2 * second),
                ("/camera", 1_500_000_000),
                ("/camera", 2_500_000_000),
                ("/camera", 10 * second),
            ],
            min_duration_sec=2.5,
            max_gap_sec=2.0,
        )

        # 虽然有效时长达到 2.5 秒阈值，但默认 fail_on_rollback=True，故整体失败。
        self.assertFalse(report["valid"])
        self.assertEqual(report["rollback_count"], 1)
        self.assertEqual(report["effective_duration_sec"], 3.0)
        self.assertEqual(report["duration_source_topic"], "/camera")
        camera = report["topics"]["/camera"]
        self.assertEqual(camera["gap_count"], 1)
        self.assertEqual(camera["segment_count"], 3)
        self.assertEqual(camera["longest_continuous_duration_sec"], 2.0)
        self.assertEqual(camera["rollback_examples"][0]["delta_ns"], -500_000_000)

    def test_tolerance_reports_minor_backtrack_without_failing(self) -> None:
        """容差边界内的负跳变应单独统计，但不按正式回退判失败。"""
        report = analyze_timestamps(
            [("/imu", 100), ("/imu", 99), ("/imu", 200)],
            min_duration_sec=0,
            max_gap_sec=1,
            rollback_tolerance_ns=1,
        )
        self.assertTrue(report["valid"])
        self.assertEqual(report["rollback_count"], 0)
        self.assertEqual(report["topics"]["/imu"]["minor_backtrack_count"], 1)

    def test_validates_real_mcap_in_physical_record_order(self) -> None:
        """压缩分块、带索引的真实 MCAP 必须保持写入顺序检测回退。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rollback.mcap"
            with path.open("wb") as stream:
                # 很小的 chunk_size 强制消息跨多个压缩分块；默认 Writer 同时生成
                # 索引，覆盖 rosbag2 MCAP 常见的“分块 + 索引”读取路径。
                writer = Writer(stream, chunk_size=80)
                writer.start(profile="ros2", library="test")
                schema_id = writer.register_schema("std_msgs/msg/String", "ros2msg", b"string data")
                channel_id = writer.register_channel("/status", "cdr", schema_id)
                # 第三条时间戳从 2 秒回退到 1.5 秒。若读取器错误地按 log_time
                # 排序，序列会变成 1、1.5、2、2.5 秒，测试就无法观察到回退。
                for timestamp in (1_000_000_000, 2_000_000_000, 1_500_000_000, 2_500_000_000):
                    writer.add_message(channel_id, timestamp, b"x", timestamp)
                writer.finish()

            report = validate_mcap(path, min_duration_sec=2, max_gap_sec=2)
            self.assertFalse(report["valid"])
            self.assertTrue(report["crc"]["valid"])
            self.assertTrue(report["crc"]["data_protected"])
            self.assertEqual(report["rollback_count"], 1)
            self.assertEqual(report["effective_duration_sec"], 2.0)
            # CLI 的未通过检测应返回 2，而不是把数据质量问题误报为程序错误 1。
            with redirect_stdout(StringIO()):
                self.assertEqual(main([str(path), "--min-duration-sec", "2", "--max-gap-sec", "2"]), 2)

    def test_requested_missing_topic_fails(self) -> None:
        """显式指定但不存在的关键 topic 必须使 required_topics_present 失败。"""
        report = analyze_timestamps(
            [("/present", 0), ("/present", 1)],
            min_duration_sec=0,
            required_topics=["/present", "/missing"],
        )
        self.assertFalse(report["valid"])
        self.assertEqual(report["missing_topics"], ["/missing"])

    def test_requested_topic_must_individually_meet_duration(self) -> None:
        """文件整体够长时，显式关键 topic 仍须分别满足最小时长。"""
        # /fast 达到 2 秒，但 /slow 只有 0.1 秒。该用例防止“最长 topic 达标”
        # 错误覆盖关键低频 topic 数据不足的问题。
        report = analyze_timestamps(
            [("/fast", 0), ("/slow", 0), ("/fast", 2_000_000_000), ("/slow", 100_000_000)],
            min_duration_sec=1,
            max_gap_sec=2,
            required_topics=["/fast", "/slow"],
        )
        self.assertFalse(report["valid"])
        self.assertFalse(report["checks"]["required_topics_min_effective_duration"])
        self.assertFalse(report["topics"]["/slow"]["valid"])

    def test_rejects_non_finite_duration_parameters(self) -> None:
        """NaN/Inf 不能进入阈值比较或最终 JSON 报告。"""
        with self.assertRaisesRegex(ValueError, "有限数值"):
            analyze_timestamps([], min_duration_sec=float("nan"))

    def test_detects_frame_loss_from_sequence(self) -> None:
        """可用 sequence 应优先于时间间隔，并准确计算缺失序号数量。"""
        report = analyze_timestamps(
            [
                ("/camera", 0, 0),
                ("/camera", 100_000_000, 1),
                ("/camera", 300_000_000, 3),
                ("/camera", 400_000_000, 4),
            ],
            min_duration_sec=0,
            expected_rates_hz={"/camera": 10},
            max_frame_loss_ratio=0.1,
        )
        loss = report["topics"]["/camera"]["frame_loss"]
        self.assertEqual(loss["source"], "sequence")
        self.assertEqual(loss["estimated_lost_frames"], 1)
        self.assertEqual(loss["loss_ratio"], 0.2)
        self.assertFalse(report["valid"])

    def test_falls_back_to_expected_rate_when_sequence_is_constant(self) -> None:
        """rosbag2 常见的恒 0 sequence 不可用时，应按期望频率估算丢帧。"""
        report = analyze_timestamps(
            [("/imu", 0, 0), ("/imu", 100_000_000, 0), ("/imu", 300_000_000, 0)],
            min_duration_sec=0,
            expected_rates_hz={"/imu": 10},
        )
        loss = report["topics"]["/imu"]["frame_loss"]
        self.assertEqual(loss["source"], "timestamp")
        self.assertEqual(loss["estimated_lost_frames"], 1)
        self.assertFalse(loss["valid"])

    def test_crc_corruption_returns_quality_failure(self) -> None:
        """payload 被篡改后必须返回结构化 CRC 失败，而不是继续解释消息。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corrupt.mcap"
            with path.open("wb") as stream:
                writer = Writer(stream, compression=CompressionType.NONE)
                writer.start(profile="ros2", library="test")
                schema_id = writer.register_schema("std_msgs/msg/String", "ros2msg", b"string data")
                channel_id = writer.register_channel("/status", "cdr", schema_id)
                writer.add_message(channel_id, 0, b"unique-payload", 0)
                writer.add_message(channel_id, 1_000_000_000, b"unique-payload", 1_000_000_000)
                writer.finish()

            payload = path.read_bytes()
            self.assertIn(b"unique-payload", payload)
            path.write_bytes(payload.replace(b"unique-payload", b"unique-payloae", 1))
            report = validate_mcap(path, min_duration_sec=0)
            self.assertFalse(report["valid"])
            self.assertFalse(report["crc"]["valid"])
            self.assertIn("crc validation failed", report["crc"]["error"])

    def test_missing_crc_fails_unless_explicitly_allowed(self) -> None:
        """没有写入 CRC 时默认不可声称校验通过，但可配置为仅告警。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "no_crc.mcap"
            with path.open("wb") as stream:
                writer = Writer(stream, enable_crcs=False, enable_data_crcs=False)
                writer.start(profile="ros2", library="test")
                schema_id = writer.register_schema("std_msgs/msg/String", "ros2msg", b"string data")
                channel_id = writer.register_channel("/status", "cdr", schema_id)
                writer.add_message(channel_id, 0, b"x", 0)
                writer.add_message(channel_id, 1_000_000_000, b"x", 1_000_000_000)
                writer.finish()

            strict = validate_mcap(path, min_duration_sec=0)
            allowed = validate_mcap(path, min_duration_sec=0, require_crc=False)
            self.assertFalse(strict["valid"])
            self.assertEqual(strict["crc"]["coverage"], "none")
            self.assertTrue(allowed["valid"])

    def test_topic_integrity_reports_missing_empty_and_unexpected(self) -> None:
        """完整性报告应区分缺失/空 topic 与期望集合之外的 topic。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "topics.mcap"
            with path.open("wb") as stream:
                writer = Writer(stream)
                writer.start(profile="ros2", library="test")
                schema_id = writer.register_schema("std_msgs/msg/String", "ros2msg", b"string data")
                present_id = writer.register_channel("/present", "cdr", schema_id)
                writer.register_channel("/empty", "cdr", schema_id)
                unexpected_id = writer.register_channel("/unexpected", "cdr", schema_id)
                writer.add_message(present_id, 0, b"x", 0)
                writer.add_message(present_id, 1_000_000_000, b"x", 1_000_000_000)
                writer.add_message(unexpected_id, 0, b"x", 0)
                writer.add_message(unexpected_id, 1_000_000_000, b"x", 1_000_000_000)
                writer.finish()

            report = validate_mcap(
                path,
                min_duration_sec=0,
                expected_topics=["/present", "/empty", "/missing"],
                strict_topics=True,
            )
            integrity = report["topic_integrity"]
            self.assertFalse(integrity["valid"])
            self.assertEqual(integrity["missing_topics"], ["/empty", "/missing"])
            self.assertEqual(integrity["empty_topics"], ["/empty"])
            self.assertEqual(integrity["unexpected_topics"], ["/unexpected"])


if __name__ == "__main__":
    # 允许直接执行本测试文件，也支持 unittest discover 自动发现。
    unittest.main()
