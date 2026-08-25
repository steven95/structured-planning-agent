"""结构化独立规划引擎 Agent。

设计理念：符号系统主导 + LLM 语义补充
- 计划 100% 结构化可校验，杜绝自然语言黑盒
- 状态机驱动执行流转，LLM 不干预常规状态变更
- 分级重规划，严格约束 LLM 权限，避免执行失控
- 标准三层对接：北向编排层 / 南向执行层 / 侧向记忆层
"""

from structured_planning_agent.engine import PlanningEngine
from structured_planning_agent.models.enums import (
    FailureStrategy,
    PlanStatus,
    TaskStatus,
    TaskType,
)
from structured_planning_agent.models.entities import Plan, Step, SubTask

__version__ = "1.0.0"

__all__ = [
    "PlanningEngine",
    "FailureStrategy",
    "PlanStatus",
    "TaskStatus",
    "TaskType",
    "Plan",
    "Step",
    "SubTask",
    "__version__",
]
