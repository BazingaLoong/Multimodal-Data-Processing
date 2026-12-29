"""算子说明文档与源码注释覆盖回归测试。

该测试不评价中文措辞，而是防止新增或重构算子时意外删除模块边界说明、主入口
docstring 或参考手册条目。算法行为由各领域测试覆盖；这里仅固化文档完整性的
最低机械约束。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


# 每个算法文件只选择对调用方公开的主入口。私有辅助函数仍应有短 docstring，
# 但不要求重复完整参数手册，以免源码注释和 operator-reference.md 大段复制。
DOCUMENTED_OPERATORS = {
    "timestamp_rollback": "classify_timestamp_delta",
    "effective_duration": "add_effective_interval",
    "crc_validation": "iter_crc_validated_messages",
    "frame_loss": "build_topic_frame_loss_report",
    "topic_integrity": "build_topic_integrity_report",
    "action_discontinuity": "detect_action_discontinuities",
    "collision_severity": "detect_collision_severity",
    "joint_limit": "detect_joint_limits",
    "singularity": "detect_singularities",
    "invalid_image_filter": "analyze_image_usability",
    "multiview_alignment": "detect_multiview_alignment",
    "idle_interval": "detect_idle_intervals",
    "timestamp_alignment": "align_time_series",
    "action_smoothing": "smooth_actions_ema",
    "invalid_segment_crop": "build_valid_segments",
    "action_space_transform": "build_dual_action_space",
}


# 从当前测试文件定位仓库根目录，不依赖 pytest 启动时的工作目录。
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ALGORITHM_ROOT = REPOSITORY_ROOT / "embodied_pipeline" / "algorithms"
REFERENCE_DOCUMENT = REPOSITORY_ROOT / "docs" / "operator-reference.md"


@pytest.mark.parametrize(("module_name", "entry_name"), DOCUMENTED_OPERATORS.items())
def test_operator_source_has_detailed_boundary_and_entry_documentation(
    module_name: str,
    entry_name: str,
) -> None:
    """每个算子必须具有模块边界说明、主入口说明和关键分支行内注释。"""
    # 使用 AST 读取 docstring，测试不依赖包是否以 editable 模式安装，也不会在
    # 文档检查阶段执行算子模块的第三方依赖导入逻辑。
    source_path = ALGORITHM_ROOT / f"{module_name}.py"
    source_text = source_path.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source_text)
    module_documentation = ast.get_docstring(syntax_tree) or ""
    entry_node = next(
        (
            node
            for node in syntax_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_name
        ),
        None,
    )
    assert entry_node is not None, f"{module_name} 缺少主入口 {entry_name}"
    entry_documentation = ast.get_docstring(entry_node) or ""

    # 长度只作为防止说明退化成一句话的下限，不把具体语言或格式写死。
    assert len(module_documentation) >= 80, f"{module_name} 缺少详细模块职责与边界说明"
    assert len(entry_documentation) >= 80, f"{module_name}.{entry_name} 缺少详细入口说明"

    # 公共和私有辅助函数都必须解释输入规范化、数学计算或报告构造职责。完整参数
    # 契约集中在主入口，辅助函数至少保留非空且可读的本地说明。
    function_nodes = [
        node
        for node in ast.walk(syntax_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    undocumented_functions = [
        node.name for node in function_nodes if len(ast.get_docstring(node) or "") < 10
    ]
    assert not undocumented_functions, (
        f"{module_name} 存在缺少职责说明的函数: {undocumented_functions}"
    )

    # 至少三个独立行注释用于解释关键公式、分支原因或降级策略；docstring 不计入。
    source_lines = source_text.splitlines()
    inline_comment_count = sum(line.lstrip().startswith("#") for line in source_lines)
    assert inline_comment_count >= 3, f"{module_name} 的关键实现分支缺少行内注释"


def test_reference_manual_covers_every_developed_operator() -> None:
    """参考手册必须逐一引用全部算法文件与主入口，避免孤立算子没有使用说明。"""
    manual = REFERENCE_DOCUMENT.read_text(encoding="utf-8")

    assert "输入契约" in manual
    assert "执行逻辑" in manual
    assert "关键参数" in manual
    assert "边界说明" in manual

    for module_name, entry_name in DOCUMENTED_OPERATORS.items():
        assert f"{module_name}.py" in manual, f"参考手册缺少 {module_name}.py"
        assert entry_name in manual, f"参考手册缺少入口 {entry_name}"


def test_algorithm_directory_has_no_undocumented_python_module() -> None:
    """新增算法文件必须同步登记到参考手册覆盖映射。"""
    implemented_modules = {
        path.stem for path in ALGORITHM_ROOT.glob("*.py") if path.name != "__init__.py"
    }
    assert implemented_modules == set(DOCUMENTED_OPERATORS)
