"""异步执行循环：驱动计划从 PENDING 到终结。

调度策略：
- 满足依赖的子任务进入并发执行（max_concurrency 可控）
- 步骤失败 → 步骤级自动重试（指数退避）→ 子任务级策略 → 全局重规划
- 每完成一步自动 checkpoint（可配置）
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Callable

from structured_planning_agent.exceptions import (
    ReplanBudgetExhausted,
    ToolNotFoundError,
)
from structured_planning_agent.execution.registry import ToolRegistry
from structured_planning_agent.execution.state_machine import PlanStateMachine
from structured_planning_agent.models.entities import Plan, Step, SubTask
from structured_planning_agent.models.enums import (
    FailureStrategy,
    PlanStatus,
    TaskStatus,
)
from structured_planning_agent.models.events import Event, EventKind
from structured_planning_agent.replanning.replanner import Replanner
from structured_planning_agent.store import PlanStore

logger = logging.getLogger("spa.runner")


class PlanRunner:
    """计划执行循环。"""

    def __init__(
        self,
        sm: PlanStateMachine,
        registry: ToolRegistry,
        replanner: Replanner,
        *,
        store: PlanStore | None = None,
        auto_checkpoint: bool = True,
        default_step_timeout: float = 60.0,
        max_concurrency: int = 1,
        retry_backoff_base: float = 1.0,
        retry_backoff_max: float = 8.0,
    ) -> None:
        self.sm = sm
        self.registry = registry
        self.replanner = replanner
        self.store = store
        self.auto_checkpoint = auto_checkpoint
        self.default_step_timeout = default_step_timeout
        self.max_concurrency = max(1, max_concurrency)
        self.backoff_base = retry_backoff_base
        self.backoff_max = retry_backoff_max
        self._handlers: list[Callable[[Event], None]] = []

    # ---------- 事件 ----------

    def subscribe(self, handler: Callable[[Event], None]) -> None:
        self._handlers.append(handler)

    def _emit(self, kind: EventKind, **payload: object) -> None:
        event = Event(kind=kind, plan_id=self.sm.plan.plan_id, payload=dict(payload))
        for handler in self._handlers:
            try:
                handler(event)
            except Exception:  # noqa: BLE001 - 订阅方异常不阻断执行
                logger.exception("事件订阅方处理异常: %s", kind)

    # ---------- 主循环 ----------

    async def run(self) -> PlanStatus:
        plan = self.sm.plan
        self.sm.start_plan()
        self._emit(EventKind.PLAN_STARTED, status=plan.status.value)
        self._checkpoint()
        started = time.perf_counter()

        while not self.sm.is_done:
            runnable = self.sm.get_runnable_subtasks()
            if runnable:
                await self._execute_batch(runnable)
                self.sm.evaluate_plan()
                continue

            # 无就绪子任务：评估是否为终结状态，否则尝试全局重规划
            self.sm.evaluate_plan()
            if self.sm.is_done:
                break
            if await self._try_global_replan():
                continue
            break

        final = self.sm.evaluate_plan()
        duration = round(time.perf_counter() - started, 3)
        if final == PlanStatus.SUCCESS:
            self._emit(EventKind.PLAN_COMPLETED, duration_s=duration)
            logger.info("计划[%s] 执行成功，耗时 %.2fs", plan.plan_id, duration)
        else:
            self._emit(EventKind.PLAN_FAILED, status=final.value, duration_s=duration)
            logger.warning("计划[%s] 执行失败，状态=%s", plan.plan_id, final.value)
        self._checkpoint()
        return final

    async def _execute_batch(self, runnable: list[SubTask]) -> None:
        sem = asyncio.Semaphore(self.max_concurrency)
        tasks = [self._run_subtask(st, sem) for st in runnable]
        await asyncio.gather(*tasks, return_exceptions=False)

    async def _run_subtask(self, st: SubTask, sem: asyncio.Semaphore) -> None:
        async with sem:
            if st.status != TaskStatus.PENDING:
                return
            self.sm.begin_subtask(st)
            self._emit(
                EventKind.SUBTASK_STARTED,
                subtask_id=st.sub_task_id,
                name=st.name,
            )
            while True:
                st.evaluate()
                if st.status in (
                    TaskStatus.SUCCESS,
                    TaskStatus.FAILED,
                    TaskStatus.SKIPPED,
                ):
                    break
                step = self.sm.next_step(st.sub_task_id)
                if step is None:
                    st.evaluate()
                    break
                action = await self._execute_step(st, step)
                if action in ("break", "replanned"):
                    break

            final = st.evaluate()
            if final == TaskStatus.SUCCESS:
                self._emit(
                    EventKind.SUBTASK_COMPLETED,
                    subtask_id=st.sub_task_id,
                    name=st.name,
                )
            elif final == TaskStatus.FAILED:
                self._emit(
                    EventKind.SUBTASK_FAILED,
                    subtask_id=st.sub_task_id,
                    name=st.name,
                )

    async def _execute_step(self, st: SubTask, step: Step) -> str:
        """执行单个步骤，返回控制信号：ok / retry / break / replanned。"""
        sm = self.sm
        sm.begin_step(step)
        self._emit(
            EventKind.STEP_STARTED,
            step_id=step.step_id,
            name=step.name,
            action=step.action,
            subtask_id=st.sub_task_id,
        )

        result = await self._run_tool(step)

        if result.success:
            sm.finish_step(step, True, result.output)
            self._emit(
                EventKind.STEP_SUCCEEDED,
                step_id=step.step_id,
                duration_ms=result.duration_ms,
            )
            self._checkpoint()
            return "ok"

        sm.finish_step(step, False, result.error)
        self._emit(
            EventKind.STEP_FAILED,
            step_id=step.step_id,
            error=result.error,
        )
        return await self._handle_step_failure(st, step, result.error)

    async def _run_tool(self, step: Step):
        """执行工具并应用超时；未注册工具归一化为失败结果。"""
        try:
            tool = self.registry.get(step.action)
        except ToolNotFoundError as exc:
            return type(
                "R", (), {"success": False, "error": str(exc), "duration_ms": 0.0}
            )()

        timeout = step.timeout or self.default_step_timeout
        try:
            return await asyncio.wait_for(tool(**step.args), timeout=timeout)
        except asyncio.TimeoutError:
            return type(
                "R",
                (),
                {
                    "success": False,
                    "error": f"步骤[{step.name}] 执行超时(>{timeout}s)",
                    "duration_ms": timeout * 1000,
                },
            )()

    async def _handle_step_failure(self, st: SubTask, step: Step, error: str) -> str:
        """步骤失败后的分级处理。返回控制信号。"""
        # 1) 步骤级自动重试（纯规则，指数退避）
        if self.replanner.step_retry(step):
            self._emit(
                EventKind.STEP_RETRYING,
                step_id=step.step_id,
                retry_count=step.retry_count,
                max_retries=step.max_retries,
            )
            await asyncio.sleep(self._backoff(step.retry_count))
            return "retry"

        # 2) 步骤预算耗尽 → 子任务级策略
        return await self._handle_subtask_failure(st, error)

    async def _handle_subtask_failure(self, st: SubTask, reason: str) -> str:
        strategy = st.failure_strategy
        try:
            if strategy == FailureStrategy.SKIP:
                st.status = TaskStatus.SKIPPED
                logger.warning("子任务[%s] 被跳过", st.name)
                return "break"

            if strategy == FailureStrategy.RETRY:
                if st.can_replan():
                    st.reset_for_replan()
                    return "replanned"
                st.status = TaskStatus.FAILED
                return "break"

            if strategy == FailureStrategy.REPLAN_SUBTASK:
                await self.replanner.subtask_replan(st, reason)
                self._emit(
                    EventKind.REPLAN_SUBTASK,
                    subtask_id=st.sub_task_id,
                    reason=reason,
                )
                return "replanned"

            if strategy == FailureStrategy.REPLAN_GLOBAL:
                # 标记失败，主循环将触发全局重规划
                st.status = TaskStatus.FAILED
                return "break"
        except ReplanBudgetExhausted:
            st.status = TaskStatus.FAILED
            logger.warning(
                "子任务[%s] 重规划预算耗尽，标记失败", st.name
            )
        return "break"

    async def _try_global_replan(self) -> bool:
        """无就绪子任务且未终结时尝试全局重规划。"""
        try:
            await self.replanner.global_replan(self.sm.plan)
            self._emit(
                EventKind.REPLAN_GLOBAL,
                version=self.sm.plan.version,
            )
            return True
        except ReplanBudgetExhausted:
            logger.warning("全局重规划预算耗尽，计划终止为失败")
            self.sm.plan.status = PlanStatus.FAILED
            return False

    def _backoff(self, retry_count: int) -> float:
        base = min(self.backoff_base * (2 ** (retry_count - 1)), self.backoff_max)
        return base + random.uniform(0, base * 0.2)

    def _checkpoint(self) -> None:
        if self.auto_checkpoint and self.store is not None:
            try:
                path = self.store.save(self.sm.plan)
                self._emit(EventKind.CHECKPOINT_SAVED, path=path)
            except Exception:  # noqa: BLE001
                logger.exception("checkpoint 保存失败")
