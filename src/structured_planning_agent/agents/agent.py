"""角色化 Agent 定义：每个 Agent 是可独立执行的"规划-执行"闭环角色。

Agent 内部复用 PlanningEngine，因此天然继承：模板兜底、静态+语义校验、
三级重规划、checkpoint、向量记忆等既有能力。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from structured_planning_agent.engine import PlanningEngine
from structured_planning_agent.models.entities import Plan
from structured_planning_agent.models.enums import PlanStatus, TaskType

logger = logging.getLogger("spa.agents")


class AgentStatus(str, Enum):
    OK = "ok"
    FAILED = "failed"
    PARTIAL = "partial"


@dataclass
class AgentMessage:
    """Agent 间传递的结构化消息。"""

    role: str
    content: str
    payload: dict = field(default_factory=dict)


@dataclass
class AgentResult:
    """单个 Agent 的执行产出。"""

    agent_name: str
    status: AgentStatus
    summary: str
    data: dict = field(default_factory=dict)
    messages: list[AgentMessage] = field(default_factory=list)


class BaseAgent(ABC):
    """Agent 基类。"""

    name: str = "base"
    role: str = "通用角色"
    description: str = ""

    def __init__(self, engine: PlanningEngine | None = None) -> None:
        self.engine = engine or PlanningEngine()

    @abstractmethod
    def execute(
        self, task: str, task_type: TaskType, context: list[AgentMessage] | None = None
    ) -> AgentResult:
        """执行单个任务，返回结构化结果。"""

    def _ok(self, summary: str, **data) -> AgentResult:
        return AgentResult(
            agent_name=self.name, status=AgentStatus.OK, summary=summary, data=data
        )

    def _fail(self, summary: str, **data) -> AgentResult:
        return AgentResult(
            agent_name=self.name, status=AgentStatus.FAILED, summary=summary, data=data
        )


class PlannerAgent(BaseAgent):
    """规划 Agent：接收任务，产出结构化计划。"""

    name = "planner"
    role = "任务规划"
    description = "将模糊任务拆解为结构化子任务计划，并完成静态+语义校验"

    def execute(
        self, task: str, task_type: TaskType, context: list[AgentMessage] | None = None
    ) -> AgentResult:
        try:
            plan = self.engine.create_plan(task, task_type)
        except Exception as exc:  # noqa: BLE001
            logger.exception("规划失败")
            return self._fail(f"规划失败: {exc}", task=task)
        summary = (
            f"计划 {plan.plan_id} v{plan.version}：{len(plan.sub_tasks)} 个子任务"
            f"，共 {plan.total_estimated_steps} 步"
        )
        return self._ok(
            summary,
            plan=plan.model_dump(mode="json"),
            plan_id=plan.plan_id,
        )


class ExecutorAgent(BaseAgent):
    """执行 Agent：执行计划直至终结态，产出执行结果。"""

    name = "executor"
    role = "计划执行"
    description = "执行结构化计划，借助三级重规划与 checkpoint 推进到终结态"

    def execute(
        self, task: str, task_type: TaskType, context: list[AgentMessage] | None = None
    ) -> AgentResult:
        try:
            plan = self.engine.create_plan(task, task_type)
            status = self.engine.run_sync(plan)
        except Exception as exc:  # noqa: BLE001
            logger.exception("执行失败")
            return self._fail(f"执行异常: {exc}", task=task)
        astatus = (
            AgentStatus.OK
            if status == PlanStatus.SUCCESS
            else AgentStatus.FAILED
            if status == PlanStatus.FAILED
            else AgentStatus.PARTIAL
        )
        done = sum(
            1
            for st in plan.sub_tasks
            for s in st.steps
            if s.status.value in ("success", "skipped")
        )
        summary = (
            f"执行完成: {status.value}（{done}/{plan.total_estimated_steps} 步）"
            f"，全局重规划 {plan.global_replan_count} 次"
        )
        return AgentResult(
            agent_name=self.name,
            status=astatus,
            summary=summary,
            data={
                "status": status.value,
                "plan_id": plan.plan_id,
                "plan": plan.model_dump(mode="json"),
                "subtasks": [
                    {
                        "name": st.name,
                        "status": st.status.value,
                        "steps": [
                            {"name": s.name, "status": s.status.value, "result": s.result}
                            for s in st.steps
                        ],
                    }
                    for st in plan.sub_tasks
                ],
            },
        )


class ReviewerAgent(BaseAgent):
    """评审 Agent：对计划或执行结果做验收评审，产出结构化意见。"""

    name = "reviewer"
    role = "质量评审"
    description = "基于验收标准与执行结果生成评审结论与改进建议"

    def execute(
        self, task: str, task_type: TaskType, context: list[AgentMessage] | None = None
    ) -> AgentResult:
        plan_payload = None
        for msg in context or []:
            if msg.role == "executor" and msg.payload.get("plan"):
                plan_payload = msg.payload["plan"]
                break
        if plan_payload is None:
            for msg in context or []:
                if msg.role == "planner" and msg.payload.get("plan"):
                    plan_payload = msg.payload["plan"]
                    break
        if plan_payload is None:
            return self._fail("缺少可评审的计划", task=task)

        try:
            plan = Plan.model_validate(plan_payload)
        except Exception as exc:  # noqa: BLE001
            return self._fail(f"计划实体构造失败: {exc}", task=task)

        report = self._review(plan)
        return self._ok(report, plan_id=plan.plan_id)

    @staticmethod
    def _review(plan: Plan) -> str:
        lines = [
            f"# 评审报告（计划 {plan.plan_id} v{plan.version}）",
            f"- 目标: {plan.root_task}",
            f"- 类型: {plan.task_type.value}",
            f"- 状态: {plan.status.value}",
            f"- 子任务: {len(plan.sub_tasks)} 个 / 步数: {plan.total_estimated_steps}",
            "",
        ]
        for st in plan.sub_tasks:
            done = sum(
                1 for s in st.steps if s.status.value in ("success", "skipped")
            )
            failed = sum(1 for s in st.steps if s.status.value == "failed")
            lines.append(
                f"- [{st.status.value}] {st.name}: {done}/{len(st.steps)} 步"
                + (f"，失败 {failed} 步" if failed else "")
            )
        verdict = "全部完成，可交付" if plan.status == PlanStatus.SUCCESS else "存在未完成项，需关注"
        lines.append("")
        lines.append(f"结论: {verdict}")
        return "\n".join(lines)
