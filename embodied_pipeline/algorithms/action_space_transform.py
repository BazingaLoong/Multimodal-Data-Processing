"""URDF 驱动的关节/末端双动作空间转换与物理范围归一化。

本模块使用 Python 标准库解析 URDF 串联链，并用 NumPy 实现前向运动学（FK）。
它支持把关节绝对位置、关节增量或关节速度统一为 ``joint_delta``，同时生成
``base_link`` 下的 ``ee_delta_pose=[dx,dy,dz,rx,ry,rz]``。没有 IK 求解器时，
末端动作到关节动作的反向转换明确不提供。
"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np


SUPPORTED_JOINT_TYPES = {"fixed", "revolute", "continuous", "prismatic"}
MOVABLE_JOINT_TYPES = {"revolute", "continuous", "prismatic"}


def _parse_vector(text: str | None, default: Sequence[float], name: str) -> np.ndarray:
    """解析 URDF 中以空格分隔的三维向量。"""
    if text is None:
        return np.asarray(default, dtype=np.float64)
    try:
        values = np.asarray([float(value) for value in text.split()], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"URDF {name} 包含非数值") from exc
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"URDF {name} 必须包含三个有限数值")
    return values


def _read_urdf_text(source: str | Path) -> str:
    """接受 XML 文本或文件路径；不加载网络资源。"""
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    stripped = source.lstrip()
    return source if stripped.startswith("<") else Path(source).read_text(encoding="utf-8")


def load_urdf_chain(
    source: str | Path,
    *,
    base_link: str,
    end_effector_link: str,
) -> dict[str, Any]:
    """从 URDF 读取 base 到末端的唯一父链和可动关节顺序。

    Args:
        source: URDF XML 文本、字符串路径或 :class:`pathlib.Path`。不访问网络。
        base_link: 运动链参考基座 link 名称。
        end_effector_link: 运动链末端 link 名称。

    Returns:
        包含完整关节链、可动关节名称/类型/连续索引及 URDF 限制的模型字典。
        ``joint_names`` 的顺序就是后续 FK 和动作输出的唯一目标顺序。

    Raises:
        ValueError: XML 非法、链不连通/成环、child 重复、关节类型不支持、mimic
            关节缺少外部耦合处理，或关节轴/限位非法。

    Notes:
        URDF 是树结构，因此从末端沿 ``child -> parent`` 可以唯一回溯到基座。
        planar、floating 和 mimic 关节需要额外约束求解，本实现显式拒绝而不猜测。
    """
    # 相同基座和末端没有动作链语义；空名称通常意味着配置键漏填，应尽早失败。
    if not base_link or not end_effector_link or base_link == end_effector_link:
        raise ValueError("base_link 与 end_effector_link 必须是不同的非空名称")
    try:
        root = ET.fromstring(_read_urdf_text(source))
    except ET.ParseError as exc:
        raise ValueError(f"URDF XML 解析失败: {exc}") from exc

    # child link 在树中只能有一个父关节，以 child 为键可直接反向追溯到基座。
    joints_by_child: dict[str, dict[str, Any]] = {}
    for element in root:
        if element.tag.split("}")[-1] != "joint":
            continue
        name = element.attrib.get("name", "")
        joint_type = element.attrib.get("type", "")
        if not name or joint_type not in SUPPORTED_JOINT_TYPES:
            raise ValueError(f"URDF 关节 {name!r} 类型不受支持: {joint_type!r}")
        parent_element = element.find("parent")
        child_element = element.find("child")
        if parent_element is None or child_element is None:
            raise ValueError(f"URDF 关节 {name} 缺少 parent 或 child")
        parent = parent_element.attrib.get("link", "")
        child = child_element.attrib.get("link", "")
        if not parent or not child or child in joints_by_child:
            raise ValueError(f"URDF 关节 {name} 的父子 link 无效或 child 重复")
        if element.find("mimic") is not None:
            raise ValueError(f"URDF 关节 {name} 是 mimic 关节，当前需要外部耦合约束")

        # URDF origin 表示父 link 到关节坐标系的固定变换；缺失时使用单位变换。
        origin_element = element.find("origin")
        xyz = _parse_vector(
            origin_element.attrib.get("xyz") if origin_element is not None else None,
            (0.0, 0.0, 0.0),
            f"joint {name} origin xyz",
        )
        rpy = _parse_vector(
            origin_element.attrib.get("rpy") if origin_element is not None else None,
            (0.0, 0.0, 0.0),
            f"joint {name} origin rpy",
        )
        # URDF 未写 axis 时规范默认 x 轴；可动关节归一化轴，固定关节不使用该值。
        axis_element = element.find("axis")
        axis = _parse_vector(
            axis_element.attrib.get("xyz") if axis_element is not None else None,
            (1.0, 0.0, 0.0),
            f"joint {name} axis",
        )
        if joint_type in MOVABLE_JOINT_TYPES:
            norm = float(np.linalg.norm(axis))
            if norm <= np.finfo(np.float64).eps:
                raise ValueError(f"URDF 关节 {name} 的 axis 不能为零向量")
            axis = axis / norm

        # continuous 没有位置上下界；revolute/prismatic 必须提供。速度限制可缺失，
        # 但归一化若需要从 URDF 推导尺度时会在下游显式要求它存在。
        lower = upper = velocity = None
        limit_element = element.find("limit")
        if joint_type in {"revolute", "prismatic"}:
            if limit_element is None or "lower" not in limit_element.attrib or "upper" not in limit_element.attrib:
                raise ValueError(f"URDF 关节 {name} 缺少位置上下限")
            lower = float(limit_element.attrib["lower"])
            upper = float(limit_element.attrib["upper"])
            if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
                raise ValueError(f"URDF 关节 {name} 的位置限位无效")
        if limit_element is not None and "velocity" in limit_element.attrib:
            velocity = float(limit_element.attrib["velocity"])
            if not np.isfinite(velocity) or velocity <= 0:
                raise ValueError(f"URDF 关节 {name} 的速度限位必须为正有限数值")

        joints_by_child[child] = {
            "name": name,
            "type": joint_type,
            "parent": parent,
            "child": child,
            "origin_xyz": xyz,
            "origin_rpy": rpy,
            "axis": axis,
            "lower": lower,
            "upper": upper,
            "velocity": velocity,
        }

    # 从末端向基座回溯天然得到逆序链；visited 防御错误 URDF 中的父链环。
    chain_reversed: list[dict[str, Any]] = []
    current = end_effector_link
    visited = set()
    while current != base_link:
        if current in visited:
            raise ValueError("URDF 父链存在环")
        visited.add(current)
        joint = joints_by_child.get(current)
        if joint is None:
            raise ValueError(f"URDF 中找不到从 {base_link} 到 {end_effector_link} 的完整父链")
        chain_reversed.append(joint)
        current = joint["parent"]
    # FK 需要 base -> end_effector 正序。固定关节保留在 chain 中参与固定变换，
    # 但不占用动作矩阵列。
    chain = list(reversed(chain_reversed))
    movable = [joint for joint in chain if joint["type"] in MOVABLE_JOINT_TYPES]
    if not movable:
        raise ValueError("所选 URDF 链没有可动关节")

    return {
        "base_link": base_link,
        "end_effector_link": end_effector_link,
        "chain": chain,
        "joint_names": [joint["name"] for joint in movable],
        "joint_types": [joint["type"] for joint in movable],
        "continuous_indices": [index for index, joint in enumerate(movable) if joint["type"] == "continuous"],
        "lower_limits": [joint["lower"] for joint in movable],
        "upper_limits": [joint["upper"] for joint in movable],
        "velocity_limits": [joint["velocity"] for joint in movable],
    }


def _rpy_rotation(rpy: np.ndarray) -> np.ndarray:
    """按 URDF 固定轴 RPY 约定生成旋转矩阵 Rz(yaw) Ry(pitch) Rx(roll)。"""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _origin_transform(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    """构造 URDF joint origin 的齐次变换矩阵。"""
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rpy_rotation(rpy)
    transform[:3, 3] = xyz
    return transform


def _motion_transform(joint_type: str, axis: np.ndarray, value: float) -> np.ndarray:
    """构造 revolute/continuous/prismatic 关节的变量变换。"""
    transform = np.eye(4, dtype=np.float64)
    if joint_type in {"revolute", "continuous"}:
        x, y, z = axis
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        sine = float(np.sin(value))
        cosine = float(np.cos(value))
        transform[:3, :3] = np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)
    elif joint_type == "prismatic":
        transform[:3, 3] = axis * value
    return transform


def _reorder_joint_matrix(
    values: Sequence[Sequence[float]] | np.ndarray,
    source_names: Sequence[str],
    target_names: Sequence[str],
    name: str,
) -> np.ndarray:
    """按 URDF 链顺序重排关节矩阵，并拒绝缺失或重复名称。"""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(source_names) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} 必须是有限 N×J 矩阵，且 J 与 source_joint_names 等长")
    if len(set(source_names)) != len(source_names):
        raise ValueError("source_joint_names 不能重复")
    index = {joint_name: position for position, joint_name in enumerate(source_names)}
    missing = [joint_name for joint_name in target_names if joint_name not in index]
    if missing:
        raise ValueError(f"{name} 缺少 URDF 链关节: {missing}")
    return matrix[:, [index[joint_name] for joint_name in target_names]]


def forward_kinematics(
    model: dict[str, Any],
    joint_positions: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """计算每个样本从 base_link 到 end_effector_link 的 4×4 齐次变换。

    Args:
        model: :func:`load_urdf_chain` 返回的模型字典。
        joint_positions: ``[N, J]`` 有限矩阵，列必须已按 ``model['joint_names']`` 排序。

    Returns:
        ``[N, 4, 4]`` 齐次变换，表示 ``base_link`` 坐标系中的末端位姿。

    Notes:
        每个关节先乘固定 origin 变换，再乘该关节的变量运动变换；fixed 关节只
        贡献 origin。函数执行名义刚体 FK，不补偿标定误差、柔性或齿隙。
    """
    positions = np.asarray(joint_positions, dtype=np.float64)
    joint_count = len(model["joint_names"])
    if positions.ndim != 2 or positions.shape[1] != joint_count or not np.all(np.isfinite(positions)):
        raise ValueError("joint_positions 必须是按 URDF 链顺序排列的有限 N×J 矩阵")

    # 预分配输出避免逐样本追加；movable_index 只在可动关节处消耗一列输入。
    transforms = np.empty((len(positions), 4, 4), dtype=np.float64)
    for sample_index, sample in enumerate(positions):
        transform = np.eye(4, dtype=np.float64)
        movable_index = 0
        for joint in model["chain"]:
            transform = transform @ _origin_transform(joint["origin_xyz"], joint["origin_rpy"])
            if joint["type"] in MOVABLE_JOINT_TYPES:
                transform = transform @ _motion_transform(joint["type"], joint["axis"], sample[movable_index])
                movable_index += 1
        transforms[sample_index] = transform
    return transforms


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """把旋转矩阵转换为 base_link 表达的轴角旋转向量。"""
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-10:
        return np.zeros(3, dtype=np.float64)
    if np.pi - angle < 1e-6:
        # 接近 pi 时常规反对称公式数值不稳定，使用特征值 1 对应的旋转轴。
        eigenvalues, eigenvectors = np.linalg.eig(rotation)
        axis = np.real(eigenvectors[:, int(np.argmin(np.abs(eigenvalues - 1.0)))])
        axis /= np.linalg.norm(axis)
        return axis * angle
    axis = np.array(
        [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
    ) / (2.0 * np.sin(angle))
    return axis * angle


def normalize_symmetric(
    values: Sequence[Sequence[float]] | np.ndarray,
    scales: float | Sequence[float] | np.ndarray,
    *,
    clip: bool = False,
) -> dict[str, Any]:
    """按逐维对称物理尺度归一化，并保留越界掩码。

    Args:
        values: ``[N, D]`` 有限物理量矩阵。
        scales: 正标量或 D 维正尺度；物理量除以该尺度后，绝对值 1 表示边界。
        clip: 是否把返回值裁剪到 ``[-1, 1]``。

    Returns:
        归一化值、裁剪前计算的越界掩码、实际尺度和裁剪开关。即使 ``clip=True``，
        ``out_of_range_mask`` 也保留真实越界证据，避免裁剪掩盖异常。
    """
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ValueError("待归一化 values 必须是有限二维矩阵")
    scale_vector = np.asarray(scales, dtype=np.float64)
    if scale_vector.ndim == 0:
        scale_vector = np.full(matrix.shape[1], float(scale_vector), dtype=np.float64)
    if (
        scale_vector.shape != (matrix.shape[1],)
        or not np.all(np.isfinite(scale_vector))
        or np.any(scale_vector <= 0)
    ):
        raise ValueError("scales 必须是正有限标量或与动作维度等长的向量")
    # 越界必须在 clip 之前计算；否则被裁剪到边界的异常值无法审计。
    normalized = matrix / scale_vector[None, :]
    out_of_range = np.abs(normalized) > 1.0
    return {
        "values": np.clip(normalized, -1.0, 1.0) if clip else normalized,
        "out_of_range_mask": out_of_range,
        "scales": scale_vector,
        "clipped": clip,
    }


def _normalize_gripper(values: np.ndarray, limits: tuple[float, float], clip: bool) -> dict[str, Any]:
    """将夹爪物理范围线性映射到 [-1,1]。"""
    lower, upper = limits
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError("gripper_limits 必须满足有限 lower < upper")
    normalized = 2.0 * (values - lower) / (upper - lower) - 1.0
    out_of_range = (normalized < -1.0) | (normalized > 1.0)
    return {
        "values": np.clip(normalized, -1.0, 1.0) if clip else normalized,
        "out_of_range_mask": out_of_range,
    }


def build_dual_action_space(
    model: dict[str, Any],
    joint_states: Sequence[Sequence[float]] | np.ndarray,
    action_values: Sequence[Sequence[float]] | np.ndarray,
    *,
    source_joint_names: Sequence[str],
    source_representation: str,
    control_dt_sec: float,
    gripper_values: Sequence[float] | np.ndarray | None = None,
    joint_delta_scales: float | Sequence[float] | np.ndarray | None = None,
    ee_delta_scales: Sequence[float] | np.ndarray | None = None,
    gripper_limits: tuple[float, float] | None = None,
    normalize: bool = True,
    clip_normalized: bool = False,
) -> dict[str, Any]:
    """生成关节增量与末端增量双动作空间，并可按物理范围归一化。

    Args:
        model: :func:`load_urdf_chain` 返回的 URDF 链模型。
        joint_states: ``[N, J_source]`` 当前关节位置。
        action_values: 与状态同形状的源动作。
        source_joint_names: 输入矩阵列对应的关节名称；函数据此重排到 URDF 顺序。
        source_representation: ``joint_position``、``joint_delta`` 或
            ``joint_velocity``。
        control_dt_sec: 速度动作积分为增量时使用的正控制周期。
        gripper_values: 可选 N 维夹爪物理动作，作为最后一列附加到两种空间。
        joint_delta_scales: 关节增量归一化尺度；省略时尝试 ``URDF velocity*dt``。
        ee_delta_scales: 六维 ``[dx,dy,dz,rx,ry,rz]`` 归一化尺度。
        gripper_limits: 夹爪物理下上界，线性映射到 ``[-1,1]``。
        normalize: 是否生成归一化视图；物理动作始终输出。
        clip_normalized: 是否裁剪归一化值；越界掩码始终按裁剪前值计算。

    Returns:
        URDF 顺序的当前/目标关节位置、关节增量动作、基座坐标系末端增量动作、
        关节限位掩码及可选归一化视图。两种动作空间均保留，供训练任务选择。

    Raises:
        ValueError: 名称映射、输入形状、动作表示、尺度或夹爪范围非法；末端动作
            反求关节动作需要外部 IK，当前明确报告不可用。

    Notes:
        末端位置增量为目标与当前 FK 平移之差；姿态增量为
        ``R_target @ R_current.T`` 的轴角旋转向量，均在 ``base_link`` 中表达。
    """
    # 本模块只实现 joint -> joint/EE。没有 IK 时拒绝 EE 源动作，避免伪造解。
    if source_representation not in {"joint_position", "joint_delta", "joint_velocity"}:
        if source_representation in {"ee_pose", "ee_delta_pose"}:
            raise ValueError("末端动作到关节动作需要外部 IK 求解器，当前 conversion_unavailable")
        raise ValueError("source_representation 不受支持")
    if not np.isfinite(control_dt_sec) or control_dt_sec <= 0:
        raise ValueError("control_dt_sec 必须是正有限数值")

    # 名称驱动重排是安全关键步骤：不能假设 ROS JointState 数组顺序等于 URDF 链。
    target_names = model["joint_names"]
    states = _reorder_joint_matrix(joint_states, source_joint_names, target_names, "joint_states")
    source_actions = _reorder_joint_matrix(action_values, source_joint_names, target_names, "action_values")
    if states.shape != source_actions.shape:
        raise ValueError("joint_states 与 action_values 必须具有相同采样数和关节维度")

    # 三种源表示统一成“当前状态 + 关节增量 -> 目标状态”，方便后续共用 FK。
    if source_representation == "joint_position":
        targets = source_actions.copy()
        deltas = targets - states
    elif source_representation == "joint_delta":
        deltas = source_actions.copy()
        targets = states + deltas
    else:
        deltas = source_actions * control_dt_sec
        targets = states + deltas

    # 连续关节的绝对目标差值使用最短角差，避免跨 ±pi 时生成约 2pi 的错误动作。
    for index in model["continuous_indices"]:
        deltas[:, index] = (deltas[:, index] + np.pi) % (2 * np.pi) - np.pi
        targets[:, index] = states[:, index] + deltas[:, index]

    # 当前与目标分别做 FK；末端动作是同一基座坐标系中的位姿差，而非 IK 结果。
    current_poses = forward_kinematics(model, states)
    target_poses = forward_kinematics(model, targets)
    ee_delta = np.empty((len(states), 6), dtype=np.float64)
    for sample_index in range(len(states)):
        ee_delta[sample_index, :3] = target_poses[sample_index, :3, 3] - current_poses[sample_index, :3, 3]
        # R_target * R_current^T 给出在 base_link 坐标系表达的姿态增量。
        relative_rotation = target_poses[sample_index, :3, :3] @ current_poses[sample_index, :3, :3].T
        ee_delta[sample_index, 3:] = _rotation_vector(relative_rotation)

    gripper = None
    if gripper_values is not None:
        gripper = np.asarray(gripper_values, dtype=np.float64)
        if gripper.shape != (len(states),) or not np.all(np.isfinite(gripper)):
            raise ValueError("gripper_values 必须是与动作样本数相同的一维有限数组")

    joint_action = np.column_stack([deltas, gripper]) if gripper is not None else deltas.copy()
    ee_action = np.column_stack([ee_delta, gripper]) if gripper is not None else ee_delta.copy()

    # continuous 关节在模型中上下限为 None，因此只检查有有限 URDF 边界的关节。
    joint_limit_violation = np.zeros_like(targets, dtype=bool)
    for index, (lower, upper) in enumerate(zip(model["lower_limits"], model["upper_limits"])):
        if lower is not None and upper is not None:
            joint_limit_violation[:, index] = (targets[:, index] < lower) | (targets[:, index] > upper)

    result: dict[str, Any] = {
        "valid": not np.any(joint_limit_violation),
        "source_representation": source_representation,
        "base_link": model["base_link"],
        "end_effector_link": model["end_effector_link"],
        "joint_names": list(target_names),
        "joint_state_position": states,
        "joint_target_position": targets,
        "joint_delta_action": joint_action,
        "ee_delta_pose_action": ee_action,
        "joint_limit_violation_mask": joint_limit_violation,
        "normalized": None,
    }

    # normalize=False 仍返回完整物理动作和限位检查，适合保留原始标注值。
    if not normalize:
        return result

    if joint_delta_scales is None:
        # 速度上限乘控制周期是每步最大关节增量的可解释基线；缺失时要求显式标定。
        velocity_limits = model["velocity_limits"]
        if any(limit is None for limit in velocity_limits):
            raise ValueError("URDF 缺少速度限位，必须显式提供 joint_delta_scales")
        joint_scales = np.asarray(velocity_limits, dtype=np.float64) * control_dt_sec
    else:
        joint_scales = np.asarray(joint_delta_scales, dtype=np.float64)
    joint_normalized = normalize_symmetric(deltas, joint_scales, clip=clip_normalized)

    # URDF 不定义任务允许的末端单步动作范围，因此绝不从几何尺寸猜测该尺度。
    if ee_delta_scales is None:
        raise ValueError("末端动作物理范围不能从 URDF 推导，归一化时必须提供 6 维 ee_delta_scales")
    ee_normalized = normalize_symmetric(ee_delta, ee_delta_scales, clip=clip_normalized)

    normalized_joint_values = joint_normalized["values"]
    normalized_ee_values = ee_normalized["values"]
    joint_out_of_range = joint_normalized["out_of_range_mask"]
    ee_out_of_range = ee_normalized["out_of_range_mask"]
    if gripper is not None:
        if gripper_limits is None:
            raise ValueError("存在 gripper_values 时，归一化必须提供 gripper_limits")
        gripper_normalized = _normalize_gripper(gripper, gripper_limits, clip_normalized)
        normalized_joint_values = np.column_stack([normalized_joint_values, gripper_normalized["values"]])
        normalized_ee_values = np.column_stack([normalized_ee_values, gripper_normalized["values"]])
        joint_out_of_range = np.column_stack([joint_out_of_range, gripper_normalized["out_of_range_mask"]])
        ee_out_of_range = np.column_stack([ee_out_of_range, gripper_normalized["out_of_range_mask"]])

    result["normalized"] = {
        "mode": "physical_range_symmetric",
        "joint_delta_action": normalized_joint_values,
        "ee_delta_pose_action": normalized_ee_values,
        "joint_out_of_range_mask": joint_out_of_range,
        "ee_out_of_range_mask": ee_out_of_range,
        "joint_delta_scales": joint_normalized["scales"],
        "ee_delta_scales": ee_normalized["scales"],
        "clip": clip_normalized,
    }
    # 最终 valid 同时要求目标关节不越位、两种归一化空间都不超出标定尺度。
    # 即使启用 clip，前面保存的裁剪前掩码仍会令 valid=False。
    result["valid"] = bool(
        result["valid"] and not np.any(joint_out_of_range) and not np.any(ee_out_of_range)
    )
    return result


__all__ = [
    "build_dual_action_space",
    "forward_kinematics",
    "load_urdf_chain",
    "normalize_symmetric",
]
