"""统一引擎门面：北向编排 / 南向执行 / 侧向记忆 三层标准 API。

用法：
    engine = PlanningEngine()                      # 零配置即可运行（Mock LLM）
    plan = engine.create_plan("实现加法工具", TaskType.CODING)
    status = await engine.run(plan)                # 阻塞式执行
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from structured_planning_agent.config import Settings, get_settings
from structured_planning_agent.execution.registry import ToolRegistry, build_default_registry
from structured_planning_agent.execution.runner import PlanRunner
from structured_planning_agent.execution.state_machine import PlanStateMachine
from structured_planning_agent.generation.generator import PlanGenerator
from structured_planning_agent.llm import LLMClient
from structured_planning_agent.llm.mock_client import MockLLMClient
from structured_planning_agent.llm.openai_client import OpenAIClient
from structured_planning_agent.memory import (
    MemoryBackend,
    VectorMemoryBackend,
    trajectory_from_plan,
)
from structured_planning_agent.models.entities import Plan
from structured_planning_agent.models.enums import PlanStatus, TaskStatus, TaskType
from structured_planning_agent.models.events import Event
from structured_planning_agent.replanning.replanner import Replanner
from structured_planning_agent.store import PlanStore, build_store
from structured_planning_agent.validation.semantic import SemanticValidator
from structured_planning_agent.validation.static import StaticValidator

logger = logging.getLogger("spa.engine")


def _resolve_llm(settings: Settings) -> LLMClient:
    """按配置构造 LLM 客户端；未配置真实模型时回退到确定性 Mock。"""
    if settings.llm_provider == "openai":
        try:
            return OpenAIClient(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                timeout=settings.llm_timeout,
                max_retries=settings.llm_max_retries,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenAI 客户端初始化失败，回退 Mock: %s", exc)
    return MockLLMClient()


class PlanningEngine:
    """对外统一门面。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm_client: LLMClient | None = None,
        tool_registry: ToolRegistry | None = None,
        store: PlanStore | None = None,
        memory: MemoryBackend | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_client = llm_client or _resolve_llm(self.settings)
        self.tool_registry = tool_registry or build_default_registry(self.settings)
        self.store = store or build_store(self.settings)
        if memory is not None:
            self.memory = memory
        elif self.settings.memory_dir:
            self.memory = VectorMemoryBackend(
                Path(self.settings.memory_dir) / "memory.json"
            )
        else:
            self.memory = VectorMemoryBackend()

        self.static_validator = StaticValidator(self.tool_registry.names())
        self.semantic_validator = SemanticValidator(self.llm_client)
        self.generator = PlanGenerator(
            self.llm_client,
            static_validator=self.static_validator,
            semantic_validator=self.semantic_validator,
        )
        self._plan: Plan | None = None
        self._runner: PlanRunner | None = None
        self._handlers: list[Callable[[Event], None]] = []

    # ---------- 北向：编排层 ----------

    def create_plan(self, root_task: str, task_type: TaskType) -> Plan:
        """创建结构化计划。"""
        plan = self.generator.generate(root_task, task_type)
        self._plan = plan
        self._runner = None
        return plan

    def get_status(self) -> dict:
        """获取计划整体状态快照。"""
        plan = self._plan
        if plan is None:
            return {}
        return {
            "plan_id": plan.plan_id,
            "root_task": plan.root_task,
            "task_type": plan.task_type.value,
            "status": plan.status.value,
            "version": plan.version,
            "global_replan_count": plan.global_replan_count,
            "max_global_replans": plan.max_global_replans,
            "total_steps": plan.total_estimated_steps,
            "subtasks": [
                {
                    "id": st.sub_task_id,
                    "name": st.name,
                    "status": st.status.value,
                    "steps_done": sum(
                        1 for s in st.steps if s.status == TaskStatus.SUCCESS
                    ),
                    "steps_total": len(st.steps),
                    "retry_count": st.retry_count,
                    "failure_strategy": st.failure_strategy.value,
                }
                for st in plan.sub_tasks
            ],
        }

    def subscribe(self, handler: Callable[[Event], None]) -> None:
        """订阅执行事件（runner 创建/重建时自动注入，无需在 run 前就绪）。"""
        self._handlers.append(handler)

    # ---------- 南向：工具执行层 ----------

    def register_tool(self, tool) -> None:
        """注册自定义工具到执行层。"""
        self.tool_registry.register(tool)
        self.static_validator.available_tools.add(tool.name)

    def tools(self) -> list[str]:
        return self.tool_registry.names()

    # ---------- 执行 ----------

    def _ensure_runner(self) -> PlanRunner:
        if self._runner is None and self._plan is not None:
            sm = PlanStateMachine(self._plan)
            replanner = Replanner(self.llm_client, self.generator)
            self._runner = PlanRunner(
                sm,
                self.tool_registry,
                replanner,
                store=self.store,
                auto_checkpoint=self.settings.auto_checkpoint,
                default_step_timeout=self.settings.default_step_timeout,
            )
            for handler in self._handlers:
                self._runner.subscribe(handler)
        if self._runner is None:
            raise RuntimeError("请先调用 create_plan / load_plan")
        return self._runner

    async def run(self, plan: Plan | None = None) -> PlanStatus:
        """执行计划直到终结。传入 plan 则先装载。"""
        if plan is not None:
            self._plan = plan
            self._runner = None
        runner = self._ensure_runner()
        status = await runner.run()
        self._save_trajectory()
        return status

    def run_sync(self, plan: Plan | None = None) -> PlanStatus:
        """同步包装：在临时事件循环中执行 run。"""
        import asyncio

        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self.run(plan))
        finally:
            loop.close()

    # ---------- 持久化 / 恢复 ----------

    def load_plan(self, plan_id: str) -> Plan:
        """从 checkpoint 加载计划（可继续执行或仅查看）。"""
        if self.store is None:
            raise RuntimeError("未配置存储")
        plan = self.store.load(plan_id)
        self._plan = plan
        self._runner = None
        return plan

    def list_plans(self) -> list[str]:
        return self.store.list_ids() if self.store else []

    # ---------- 侧向：记忆层 ----------

    def load_memory_context(
        self,
        root_task: str | None = None,
        task_type: TaskType | None = None,
        limit: int | None = None,
    ):
        """按任务描述做语义检索，查询历史成功轨迹辅助经验复用。

        root_task 为空时返回最近成功轨迹（可按 task_type 过滤）。
        """
        return self.memory.query(
            root_task=root_task,
            task_type=task_type,
            limit=limit or self.settings.memory_top_k,
        )

    def _save_trajectory(self) -> None:
        if self._plan is None:
            return
        try:
            self.memory.save(trajectory_from_plan(self._plan))
        except Exception:  # noqa: BLE001
            logger.exception("轨迹沉淀失败")

    # ---------- 生命周期 ----------

    def close(self) -> None:
        if isinstance(self.llm_client, (OpenAIClient,)):
            self.llm_client.close()

    def __enter__(self) -> "PlanningEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
