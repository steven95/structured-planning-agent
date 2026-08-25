"""领域异常体系：让上层可精确捕获并分类处理故障。"""

from __future__ import annotations


class PlanningError(Exception):
    """规划引擎基础异常。"""


class PlanGenerationError(PlanningError):
    """计划生成失败（多次尝试仍未通过校验）。"""

    def __init__(self, message: str, errors: list[str] | None = None):
        self.errors = errors or []
        super().__init__(f"{message} | errors={self.errors}")


class ValidationError(PlanningError):
    """计划校验失败。"""


class DependencyCycleError(ValidationError):
    """检测到循环依赖。"""


class ToolExecutionError(PlanningError):
    """工具执行失败。"""


class ToolNotFoundError(PlanningError):
    """工具未注册。"""


class TimeoutError_(PlanningError):
    """执行超时。"""


class ReplanBudgetExhausted(PlanningError):
    """重规划预算耗尽。"""


class PlanNotResumable(PlanningError):
    """计划无法恢复（不存在或状态不允许）。"""


class LLMError(PlanningError):
    """LLM 调用失败（含重试耗尽）。"""
