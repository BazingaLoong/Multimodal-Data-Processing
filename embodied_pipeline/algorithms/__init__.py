"""可独立测试和复用的具身智能数据领域算法。

模块按职责分为四组：

* 数据有效性：``timestamp_rollback``、``effective_duration``；
* 数据完整性：``crc_validation``、``frame_loss``、``topic_integrity``；
* 动作与内容质检：动作突变、碰撞、关节极限、奇点、图像、多视觉与发呆检测；
* 标注前预处理：时间戳对齐、动作平滑、无效片段裁剪与双动作空间转换。

各算法文件不隐式读写全局配置或源数据，调用方负责 MCAP/ROS2 解码、参数注入、
算子编排和报告持久化。完整执行逻辑与参数说明见 ``docs/operator-reference.md``。
"""
