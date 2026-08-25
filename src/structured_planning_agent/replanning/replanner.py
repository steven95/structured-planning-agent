"""三级重规划：步骤级(纯规则) → 子任务级(局部LLM) → 全局级(全量+次数限制)。

设计约束：
- 已成功子任务在任何重规划中都视为既定事实，不可修改
- LLM 重规划失败自动回退到符号级重置，保证流程不中断
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from structured_planning_agent.exceptions import ReplanBudgetExhausted
from structured_planning_agent.generation.generator import PlanGenerator
from structured_planning_agent.llm import ChatMessage, LLMClient
from structured_planning_agent.llm.schemas import (
    REPLAN_GLOBAL_PROMPT,
    REPLAN_SUBTASK_PROMPT,
    PlanSpec,
)
from structured_planning_agent.models.entities import Plan, Step, SubTask
from structured_planning_agent.models.enums import PlanStatus, TaskStatus

logger = logging.getLogger("spa.replan")


class Replanner:
    """分级重规划引擎。"""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        generator: PlanGenerator | None = None,
    ) -> None:
        self.llm = llm_client
        self.generator = generator

    # ---------- 步骤级：纯规则重试 ----------

    def step_retry(self, step: Step) -> bool:
        """步骤级重试：退避 + 复位。纯规则，不调用 LLM。"""
        if not step.can_retry():
            return False
        step.reset_for_retry()
        logger.info(
            "步骤[%s] 第 %d/%d 次重试",
            step.name,
            step.retry_count,
            step.max_retries,
        )
        return True

    # ---------- 子任务级：局部重规划 ----------

    async def subtask_replan(
        self, st: SubTask, failure_reason: str = ""
    ) -> bool:
        """子任务级重规划：不改变目标与工具白名单，重写执行步骤。

        返回 False 表示预算耗尽或重规划失败（调用方应标记子任务 FAILED）。
        """
        if not st.can_replan():
            raise ReplanBudgetExhausted(
                f"子任务[{st.name}] 重规划预算已耗尽 ({st.retry_count}/{st.max_retries})"
            )

        new_steps = None
        if self.llm is not None and self.generator is not None:
            try:
                new_steps = await self._llm_replan_subtask(st, failure_reason)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "子任务[%s] LLM 重规划失败，回退符号级重置: %s",
                    st.name,
                    exc,
                )

        st.reset_for_replan()
        if new_steps:
            # 替换非成功步骤为 LLM 生成的方案；保留已成功步骤
            kept = [s for s in st.steps if s.status == TaskStatus.SUCCESS]
            st.steps = kept + new_steps
        st.evaluate()
        logger.info("子任务[%s] 已重规划", st.name)
        return True

    async def _llm_replan_subtask(self, st: SubTask, failure_reason: str) -> list[Step]:
        assert self.llm is not None
        prompt = REPLAN_SUBTASK_PROMPT.format(
            goal=st.goal or st.name,
            allowed_tools=",".join(st.allowed_tools),
            failure_reason=failure_reason or "未知原因",
            success_steps="\n".join(
                f"- {s.name} ({s.action})" for s in st.steps if s.status == TaskStatus.SUCCESS
            ),
        )
        # 同步 LLM 调用投递到线程池，避免阻塞执行事件循环
        resp = await asyncio.to_thread(
            self.llm.complete, [ChatMessage(role="system", content=prompt)]
        )
        parsed = resp.parsed or {}
        steps = parsed.get("steps") or []
        # 简单校验：只保留含 name/action 的项，并构造为 Step 实体
        valid: list[Step] = []
        for s in steps:
            if isinstance(s, dict) and s.get("name") and s.get("action"):
                valid.append(
                    Step(
                        name=s["name"],
                        action=s["action"],
                        args=s.get("args") or {},
                    )
                )
        return valid

    # ---------- 全局级：全量重规划 ----------

    async def global_replan(self, plan: Plan, failure_summary: str = "") -> bool:
        """全局重规划：严格限制次数，必须复用已成功子任务。"""
        if plan.global_replan_count >= plan.max_global_replans:
            raise ReplanBudgetExhausted(
                f"全局重规划预算已耗尽 ({plan.global_replan_count}/{plan.max_global_replans})"
            )

        plan.global_replan_count += 1
        plan.version += 1
        plan.status = PlanStatus.REPLANNING

        success = [st for st in plan.sub_tasks if st.status == TaskStatus.SUCCESS]
        failed = [
            st for st in plan.sub_tasks
            if st.status == TaskStatus.FAILED and st.name
        ]

        # 尝试 LLM 重构剩余部分
        llm_applied = False
        if self.llm is not None and self.generator is not None:
            try:
                llm_applied = await self._llm_global_replan(
                    plan, success, failed, failure_summary
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("全局 LLM 重规划失败，回退符号级重置: %s", exc)

        if llm_applied:
            plan.status = PlanStatus.PENDING
            plan.recompute_estimated_steps()
            logger.info(
                "计划[%s] 全局 LLM 重构已落地 v%d (成功 %d 个子任务保留 + %d 个新子任务)",
                plan.plan_id,
                plan.version,
                len(success),
                len(plan.sub_tasks) - len(success),
            )
            return True

        # 符号级兜底：成功子任务保留，失败/阻塞子任务复位重跑
        for st in plan.sub_tasks:
            if st.status != TaskStatus.SUCCESS:
                st.reset_for_replan()
                st.status = TaskStatus.PENDING
        plan.status = PlanStatus.PENDING
        logger.info(
            "计划[%s] 全局重规划完成 v%d (已成功 %d 个子任务保留)",
            plan.plan_id,
            plan.version,
            len(success),
        )
        return True

    async def _llm_global_replan(
        self,
        plan: Plan,
        success: list[SubTask],
        failed: list[SubTask],
        failure_summary: str,
    ) -> bool:
        """真正落地 LLM 全局重构：保留成功子任务，用 LLM 方案替换失败/剩余部分。

        返回 True 表示重构已应用到 plan.sub_tasks；False 表示应回退符号级重置。
        """
        assert self.llm is not None and self.generator is not None
        prompt = REPLAN_GLOBAL_PROMPT.format(
            root_task=plan.root_task,
            success_tasks="\n".join(f"- {s.name}" for s in success) or "无",
            failed_tasks="\n".join(
                f"- {s.name}: {failure_summary or s.status.value}" for s in failed
            )
            or "无",
            schema="PlanSpec 的 JSON 表示",
        )
        # 同步 LLM 调用投递到线程池，避免阻塞执行事件循环
        resp = await asyncio.to_thread(
            self.llm.complete,
            [ChatMessage(role="system", content=prompt)],
            response_schema=PlanSpec,
        )
        if not resp.parsed:
            logger.warning("全局 LLM 重构无解析结果，回退符号级重置")
            return False
        try:
            spec = PlanSpec.model_validate(resp.parsed)
        except Exception as exc:  # noqa: BLE001
            logger.warning("全局 LLM 重构输出非法，回退符号级重置: %s", exc)
            return False
        if not spec.sub_tasks:
            logger.warning("全局 LLM 重构未产出子任务，回退符号级重置")
            return False
        return self._apply_global_spec(plan, spec, success, failed)

    def _apply_global_spec(
        self,
        plan: Plan,
        spec: PlanSpec,
        success: list[SubTask],
        failed: list[SubTask],
    ) -> bool:
        """把 LLM 全局重构方案合并进计划。

        合并策略：
        - 已成功子任务原样保留（id、状态、成果均为既定事实）
        - LLM 新子任务去掉与成功子任务同名的项，工具必须落在白名单内
        - 新子任务继承原失败子任务对成功子任务的依赖（按 id 指向）
        - 合并后走一次 Plan 构造校验（id 唯一 + 依赖存在 + 无环），失败回退
        """
        assert self.generator is not None
        try:
            new_plan = self.generator._spec_to_plan(spec, plan.root_task, plan.task_type)
        except Exception as exc:  # noqa: BLE001
            logger.warning("全局重构方案转 Plan 失败，回退符号级重置: %s", exc)
            return False

        success_names = {st.name for st in success}
        new_subtasks = [
            st for st in new_plan.sub_tasks if st.name not in success_names
        ]
        if not new_subtasks:
            logger.warning("全局 LLM 重构未产出可用新子任务，回退符号级重置")
            return False

        # 工具白名单过滤：LLM 给出的工具必须被执行层支持
        valid_tools = self.generator.static_validator.available_tools
        if valid_tools:
            filtered = [
                st for st in new_subtasks
                if set(st.allowed_tools) <= valid_tools
            ]
            if not filtered:
                logger.warning("全局 LLM 重构产出子任务工具越权，回退符号级重置")
                return False
            new_subtasks = filtered

        # 新子任务继承原失败子任务对成功子任务的依赖
        old_by_name = {f.name: f for f in failed}
        success_ids = {st.sub_task_id for st in success}
        for st in new_subtasks:
            old = old_by_name.get(st.name)
            if old is None:
                continue
            inherited = [d for d in old.dependencies if d in success_ids]
            st.dependencies = list(dict.fromkeys(inherited + st.dependencies))

        merged = list(success) + new_subtasks
        # 触发 pydantic 校验（id 唯一 + 依赖存在 + 无环），失败回退符号级
        try:
            Plan.model_validate(
                {
                    **plan.model_dump(mode="python", exclude={"sub_tasks"}),
                    "sub_tasks": merged,
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("全局重构合并校验失败，回退符号级重置: %s", exc)
            return False

        plan.sub_tasks = merged
        for st in plan.sub_tasks:
            if st.status != TaskStatus.SUCCESS:
                st.reset_for_replan()
                st.status = TaskStatus.PENDING
        plan.recompute_estimated_steps()
        return True
