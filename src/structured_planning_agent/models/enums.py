"""核心枚举定义。"""

from __future__ import annotations

from enum import Enum


class TaskStatus(str, Enum):
    """任务节点状态枚举。"""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    REPLANNING = "replanning"

    @property
    def is_terminal(self) -> bool:
        return self in (TaskStatus.SUCCESS, TaskStatus.FAILED, TaskStatus.SKIPPED)

    @property
    def is_final_success(self) -> bool:
        return self == TaskStatus.SUCCESS


class PlanStatus(str, Enum):
    """计划整体状态。"""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    REPLANNING = "replanning"


class FailureStrategy(str, Enum):
    """失败处理策略枚举。"""

    RETRY = "retry"
    SKIP = "skip"
    REPLAN_SUBTASK = "replan_subtask"
    REPLAN_GLOBAL = "replan_global"


class TaskType(str, Enum):
    """任务类型枚举，用于模板路由。"""

    CODING = "coding"
    RESEARCH = "research"
    DEPLOY = "deploy"
    DOCUMENT = "document"
    GENERIC = "generic"
