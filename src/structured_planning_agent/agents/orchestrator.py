"""编排器：把多个角色 Agent 组织成协作流程。

两种协作模式：
- PIPELINE（管线）：planner → executor → reviewer 顺序接力，结果逐级传递
- FAN_OUT（分工）：先规划，再把子任务并行分发给多个 executor 并行执行，
  最后 reviewer 汇总评审

并行执行使用线程池：每个 executor 持有独立 PlanningEngine，避免共享内部状态。
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum

from structured_planning_agent.agents.agent import (
    AgentMessage,
    AgentResult,
    AgentStatus,
    BaseAgent,
    ExecutorAgent,
    PlannerAgent,
    ReviewerAgent,
)
from structured_planning_agent.models.enums import TaskType

logger = logging.getLogger("spa.orchestrator")


class CollaborationMode(str, Enum):
    PIPELINE = "pipeline"
    FAN_OUT = "fan_out"


@dataclass
class OrchestratorReport:
    """一次协作的整体产出。"""

    root_task: str
    mode: CollaborationMode
    results: list[AgentResult] = field(default_factory=list)
    messages: list[AgentMessage] = field(default_factory=list)

    @property
    def overall_status(self) -> AgentStatus:
        if not self.results:
            return AgentStatus.FAILED
        if any(r.status == AgentStatus.FAILED for r in self.results):
            return AgentStatus.FAILED
        if any(r.status == AgentStatus.PARTIAL for r in self.results):
            return AgentStatus.PARTIAL
        return AgentStatus.OK

    def render(self) -> str:
        lines = [
            f"# 协作报告（{self.mode.value}）",
            f"- 目标: {self.root_task}",
            f"- 总体: {self.overall_status.value}",
            "",
            "## 各 Agent 结果",
        ]
        for r in self.results:
            lines.append(f"- [{r.status.value}] {r.agent_name}: {r.summary}")
        return "\n".join(lines)


class Orchestrator:
    """多 Agent 协作编排器。"""

    def __init__(
        self,
        *,
        planner: PlannerAgent | None = None,
        executor: ExecutorAgent | None = None,
        reviewer: ReviewerAgent | None = None,
        max_parallel: int = 4,
    ) -> None:
        self.planner = planner or PlannerAgent()
        self.executor = executor or ExecutorAgent()
        self.reviewer = reviewer or ReviewerAgent()
        self.max_parallel = max(1, max_parallel)

    def run(
        self,
        root_task: str,
        task_type: TaskType = TaskType.GENERIC,
        mode: CollaborationMode = CollaborationMode.PIPELINE,
    ) -> OrchestratorReport:
        if mode == CollaborationMode.FAN_OUT:
            return self._run_fan_out(root_task, task_type)
        return self._run_pipeline(root_task, task_type)

    # ---------- 管线模式 ----------

    def _run_pipeline(
        self, root_task: str, task_type: TaskType
    ) -> OrchestratorReport:
        report = OrchestratorReport(root_task=root_task, mode=CollaborationMode.PIPELINE)
        context: list[AgentMessage] = []

        plan_result = self.planner.execute(root_task, task_type)
        report.results.append(plan_result)
        report.messages.append(
            AgentMessage(role=self.planner.name, content=plan_result.summary, payload=plan_result.data)
        )
        context = report.messages
        if plan_result.status == AgentStatus.FAILED:
            return report

        exec_result = self.executor.execute(root_task, task_type, context=context)
        report.results.append(exec_result)
        report.messages.append(
            AgentMessage(role=self.executor.name, content=exec_result.summary, payload=exec_result.data)
        )
        context = report.messages

        review_result = self.reviewer.execute(root_task, task_type, context=context)
        report.results.append(review_result)
        report.messages.append(
            AgentMessage(role=self.reviewer.name, content=review_result.summary, payload=review_result.data)
        )
        return report

    # ---------- 分工模式 ----------

    def _run_fan_out(
        self, root_task: str, task_type: TaskType
    ) -> OrchestratorReport:
        report = OrchestratorReport(root_task=root_task, mode=CollaborationMode.FAN_OUT)

        # 先规划，拿到子任务列表作为分工依据
        plan_result = self.planner.execute(root_task, task_type)
        report.results.append(plan_result)
        report.messages.append(
            AgentMessage(role=self.planner.name, content=plan_result.summary, payload=plan_result.data)
        )
        if plan_result.status == AgentStatus.FAILED:
            return report

        plan_payload = plan_result.data.get("plan") or {}
        sub_task_names = [st["name"] for st in plan_payload.get("sub_tasks", [])]
        if not sub_task_names:
            sub_task_names = [root_task]

        # 并行分发：每个 executor 独立引擎
        subtask_results: list[tuple[str, AgentResult]] = []
        with ThreadPoolExecutor(max_workers=min(self.max_parallel, len(sub_task_names))) as pool:
            future_map = {
                pool.submit(self.executor.execute, name, task_type): name
                for name in sub_task_names
            }
            for future in as_completed(future_map):
                name = future_map[future]
                try:
                    res = future.result()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("分工执行子任务[%s]失败", name)
                    res = AgentResult(
                        agent_name=self.executor.name,
                        status=AgentStatus.FAILED,
                        summary=f"子任务[{name}]执行异常: {exc}",
                    )
                subtask_results.append((name, res))

        # 稳定排序展示
        order = {n: i for i, n in enumerate(sub_task_names)}
        subtask_results.sort(key=lambda item: order.get(item[0], 0))
        for name, res in subtask_results:
            report.results.append(res)
            report.messages.append(
                AgentMessage(
                    role=self.executor.name,
                    content=f"子任务[{name}] {res.summary}",
                    payload=res.data,
                )
            )

        # 汇总评审：把第一个成功的执行结果作为主计划喂给 reviewer
        review_context = [report.messages[0]]
        for _, res in subtask_results:
            if res.data.get("plan"):
                review_context.append(
                    AgentMessage(
                        role=self.executor.name,
                        content=res.summary,
                        payload=res.data,
                    )
                )
        review_result = self.reviewer.execute(root_task, task_type, context=review_context)
        report.results.append(review_result)
        report.messages.append(
            AgentMessage(role=self.reviewer.name, content=review_result.summary, payload=review_result.data)
        )
        return report
