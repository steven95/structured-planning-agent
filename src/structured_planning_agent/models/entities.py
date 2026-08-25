"""核心结构化数据模型：Step / SubTask / Plan。

全部基于 Pydantic v2，构造即校验，杜绝脏数据进入执行层。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from structured_planning_agent.exceptions import DependencyCycleError
from structured_planning_agent.models.enums import (
    FailureStrategy,
    PlanStatus,
    TaskStatus,
    TaskType,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Step(BaseModel):
    """执行步骤：原子动作，对应一次工具调用。"""

    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(default_factory=lambda: _new_id("step"))
    name: str
    action: str = Field(min_length=1, description="工具名，须与工具注册表一致")
    args: dict[str, Any] = Field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    result: str | None = None
    error: str | None = None
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=2, ge=0)
    timeout: float | None = Field(default=None, gt=0, description="单步执行超时秒数")
    started_at: str | None = None
    finished_at: str | None = None

    def mark_running(self) -> None:
        self.status = TaskStatus.RUNNING
        self.started_at = _now()

    def mark_success(self, result: str | None = None) -> None:
        self.status = TaskStatus.SUCCESS
        self.result = result
        self.finished_at = _now()

    def mark_failed(self, error: str | None = None) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.finished_at = _now()

    def reset_for_retry(self) -> None:
        """将已失败步骤复位为待执行（重试前调用）。"""
        self.status = TaskStatus.PENDING
        self.error = None
        self.finished_at = None
        self.retry_count += 1

    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries


class SubTask(BaseModel):
    """子任务：单一目标，包含多个步骤，有明确验收标准。"""

    model_config = ConfigDict(extra="forbid")

    sub_task_id: str = Field(default_factory=lambda: _new_id("st"))
    name: str = Field(min_length=1)
    goal: str | None = Field(default=None, description="子任务目标描述，供 LLM 重规划约束")
    order: int = Field(default=0, ge=0)
    dependencies: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    acceptance_criteria: list[str] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    failure_strategy: FailureStrategy = FailureStrategy.REPLAN_SUBTASK
    max_retries: int = Field(default=2, ge=0)
    allowed_tools: list[str] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0)

    def add_step(self, step: Step) -> None:
        self.steps.append(step)

    def runnable_step(self) -> Step | None:
        """返回第一个待执行步骤（并发场景下由 runner 上锁）。"""
        for step in self.steps:
            if step.status == TaskStatus.PENDING:
                return step
        return None

    def can_replan(self) -> bool:
        return self.retry_count < self.max_retries

    def reset_for_replan(self) -> None:
        """子任务级重规划：复位所有非成功步骤为待执行，并累计重规划次数。"""
        self.retry_count += 1
        for step in self.steps:
            if step.status != TaskStatus.SUCCESS:
                step.status = TaskStatus.PENDING
                step.retry_count = 0
                step.error = None
                step.finished_at = None
        self.status = TaskStatus.PENDING

    def evaluate(self) -> TaskStatus:
        """依据步骤状态重新计算子任务状态（纯符号逻辑，不调用 LLM）。"""
        if not self.steps:
            return self.status
        statuses = [s.status for s in self.steps]
        if all(s == TaskStatus.SUCCESS for s in statuses):
            self.status = TaskStatus.SUCCESS
        elif TaskStatus.REPLANNING in statuses:
            self.status = TaskStatus.REPLANNING
        elif TaskStatus.RUNNING in statuses:
            self.status = TaskStatus.RUNNING
        elif all(s.is_terminal for s in statuses) and TaskStatus.FAILED in statuses:
            # 全部步骤已终结且存在失败，说明重试预算已耗尽
            self.status = TaskStatus.FAILED
        elif TaskStatus.PENDING in statuses or TaskStatus.FAILED in statuses:
            # 存在待执行（含等待重试的失败步骤）→ 仍在推进
            self.status = TaskStatus.RUNNING
        return self.status


class Plan(BaseModel):
    """全局计划：多个子任务 + 完整任务生命周期。"""

    model_config = ConfigDict(extra="forbid")

    plan_id: str = Field(default_factory=lambda: _new_id("plan"))
    root_task: str = Field(min_length=1)
    task_type: TaskType = TaskType.GENERIC
    status: PlanStatus = PlanStatus.PENDING
    version: int = Field(default=1, ge=1)
    sub_tasks: list[SubTask] = Field(default_factory=list)
    total_estimated_steps: int = 0
    max_global_replans: int = Field(default=2, ge=0)
    global_replan_count: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    # ---------- 校验 ----------

    @field_validator("sub_tasks")
    @classmethod
    def _sub_task_ids_unique(cls, v: list[SubTask]) -> list[SubTask]:
        ids = [st.sub_task_id for st in v]
        if len(ids) != len(set(ids)):
            raise ValueError(f"子任务 ID 重复: {ids}")
        return v

    @model_validator(mode="after")
    def _validate_dependencies(self) -> "Plan":
        """静态校验：依赖存在性 + 循环依赖检测，纯代码实现，无需 LLM。"""
        id_map = {st.sub_task_id: st for st in self.sub_tasks}
        for st in self.sub_tasks:
            for dep in st.dependencies:
                if dep not in id_map:
                    raise ValueError(f"子任务[{st.name}]依赖不存在的任务: {dep}")

        visited: set[str] = set()
        visiting: set[str] = set()

        def dfs(st_id: str) -> None:
            if st_id in visiting:
                raise DependencyCycleError(f"检测到循环依赖: {st_id}")
            if st_id in visited:
                return
            visiting.add(st_id)
            for dep in id_map[st_id].dependencies:
                dfs(dep)
            visiting.remove(st_id)
            visited.add(st_id)

        for st in self.sub_tasks:
            dfs(st.sub_task_id)
        return self

    @model_validator(mode="after")
    def _touch_updated(self) -> "Plan":
        self.updated_at = _now()
        return self

    # ---------- 便捷方法 ----------

    def subtask_map(self) -> dict[str, SubTask]:
        return {st.sub_task_id: st for st in self.sub_tasks}

    def get_subtask(self, sub_task_id: str) -> SubTask | None:
        return self.subtask_map().get(sub_task_id)

    def recompute_estimated_steps(self) -> None:
        self.total_estimated_steps = sum(len(st.steps) for st in self.sub_tasks)

    def evaluate_plan(self) -> PlanStatus:
        """整体状态评估（全部子任务终结后调用）。

        特殊规则：若存在标记 REPLAN_GLOBAL 的失败子任务且全局重构预算
        未耗尽，则整体状态保持 REPLANNING（不立即 FAILED），由执行主循环
        触发 LLM 全局重构后继续推进。
        """
        if not self.sub_tasks:
            self.status = PlanStatus.FAILED
            return self.status
        sts = {st.status for st in self.sub_tasks}
        if sts == {TaskStatus.SUCCESS}:
            self.status = PlanStatus.SUCCESS
            return self.status
        if TaskStatus.REPLANNING in sts:
            self.status = PlanStatus.REPLANNING
            return self.status
        if all(st.status.is_terminal for st in self.sub_tasks):
            needs_global_replan = any(
                st.status == TaskStatus.FAILED
                and st.failure_strategy == FailureStrategy.REPLAN_GLOBAL
                for st in self.sub_tasks
            )
            if needs_global_replan and self.global_replan_count < self.max_global_replans:
                self.status = PlanStatus.REPLANNING
            else:
                self.status = PlanStatus.FAILED
            return self.status
        self.status = PlanStatus.RUNNING
        return self.status

    def model_dump_compact(self) -> dict[str, Any]:
        """导出可持久化的紧凑快照（供 checkpoint / 轨迹记录）。"""
        data = self.model_dump(mode="json")
        data.pop("updated_at", None)
        return data
