"""计划生成器：模板实例化（零 LLM）→ 可选 LLM 细节增强 → 校验闭环。

生成策略优先级：
1. 有 LLM：模板 → LLM 填充细节 → 静态+语义校验 → 通过返回
2. LLM 失败或未配置：模板直接实例化（必然结构合法）→ 返回
"""

from __future__ import annotations

import logging

from structured_planning_agent.exceptions import PlanGenerationError
from structured_planning_agent.generation.templates import (
    TemplateRegistry,
    build_default_registry,
)
from structured_planning_agent.llm import ChatMessage, LLMClient
from structured_planning_agent.llm.schemas import PLAN_GENERATION_PROMPT, PlanSpec
from structured_planning_agent.models.entities import Plan, Step, SubTask
from structured_planning_agent.models.enums import TaskType
from structured_planning_agent.validation.semantic import SemanticValidator
from structured_planning_agent.validation.static import StaticValidator

logger = logging.getLogger("spa.generation")


class PlanGenerator:
    """模板路由优先 + LLM 受限填充。"""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        *,
        templates: TemplateRegistry | None = None,
        static_validator: StaticValidator | None = None,
        semantic_validator: SemanticValidator | None = None,
    ) -> None:
        self.llm = llm_client
        self.templates = templates or build_default_registry()
        self.static_validator = static_validator or StaticValidator()
        self.semantic_validator = semantic_validator or SemanticValidator(llm_client)

    # ---------- 生成入口 ----------

    def generate(
        self, root_task: str, task_type: TaskType, max_retry: int = 3
    ) -> Plan:
        """生成 + 校验闭环，不通过则定向修正。"""
        template = self.templates.get(task_type)
        if template is None:
            raise PlanGenerationError(f"无 {task_type} 类型模板，请先注册")

        # 第一路径：LLM 增强填充
        if self.llm is not None:
            for attempt in range(max_retry):
                try:
                    candidate = self._llm_fill_plan(root_task, task_type, template)
                    errors = self._validate_candidate(candidate)
                    if not errors:
                        candidate.recompute_estimated_steps()
                        return candidate
                    logger.warning(
                        "LLM 计划未通过校验(第%d次): %s", attempt + 1, errors
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("LLM 计划生成失败(第%d次): %s", attempt + 1, exc)
                    # 校验失败/调用失败 → 回退模板实例化（降级不中断）
                    break

        # 第二路径：模板直接实例化（零 LLM 兜底）
        plan = self._instantiate_template(root_task, task_type, template)
        errors = self._validate_candidate(plan)
        if errors:
            raise PlanGenerationError("模板实例化计划未通过静态校验", errors)
        plan.recompute_estimated_steps()
        return plan

    # ---------- 模板实例化 ----------

    def _instantiate_template(
        self, root_task: str, task_type: TaskType, template
    ) -> Plan:
        """把模板结构化成 Plan：依赖用 name 映射为 sub_task_id。"""
        # 预先分配 id，确保构造 Plan 时依赖校验通过
        name_to_id: dict[str, str] = {}
        for st in template.subtasks:
            name_to_id[st.name] = f"st_{abs(hash(root_task + st.name)) % 10**8:08d}"

        sub_tasks: list[SubTask] = []
        for st in template.subtasks:
            if st.steps:
                steps = [
                    Step(
                        name=s.name,
                        action=s.action,
                        args=s.args_factory(root_task) if s.args_factory else dict(s.args),
                        timeout=s.timeout,
                    )
                    for s in st.steps
                ]
            else:
                steps = self._fallback_steps(st.name, st.allowed_tools)
            deps = [
                name_to_id[d]
                for d in st.depends_on
                if d in name_to_id
            ]
            sub_tasks.append(
                SubTask(
                    sub_task_id=name_to_id[st.name],
                    name=st.name,
                    goal=st.goal,
                    order=0,  # 之后由拓扑排序统一修正
                    dependencies=deps,
                    acceptance_criteria=list(st.acceptance_criteria),
                    allowed_tools=list(st.allowed_tools),
                    failure_strategy=st.failure_strategy,
                    max_retries=st.max_retries,
                    steps=steps,
                )
            )

        # 修正 order：按依赖拓扑给序，被依赖者先执行
        order_map = _topo_order(sub_tasks)
        for st in sub_tasks:
            st.order = order_map[st.sub_task_id]

        return Plan(
            root_task=root_task,
            task_type=task_type,
            sub_tasks=sub_tasks,
        )

    # ---------- LLM 填充 ----------

    def _llm_fill_plan(self, root_task: str, task_type: TaskType, template) -> Plan:
        """LLM 在模板骨架内填充细节，严格约束输出为 PlanSpec。"""
        assert self.llm is not None
        skeleton = "\n".join(
            f"- name: {st.name} | tools: {','.join(st.allowed_tools)}"
            for st in template.subtasks
        )
        tools = sorted(
            {t for st in template.subtasks for t in st.allowed_tools}
        )
        strategies = "retry / skip / replan_subtask / replan_global"
        prompt = (
            f"【根任务】{root_task}\n"
            f"【任务类型】{task_type.value}\n"
            + PLAN_GENERATION_PROMPT.format(
                subtasks_template=skeleton,
                schema="PlanSpec 的 JSON 表示",
                tools=",".join(tools),
                strategies=strategies,
            )
        )
        resp = self.llm.complete(
            [ChatMessage(role="system", content=prompt)],
            response_schema=PlanSpec,
        )
        parsed = resp.parsed
        if not parsed:
            raise PlanGenerationError("LLM 返回无法解析为 PlanSpec")
        spec = PlanSpec.model_validate(parsed)
        return self._spec_to_plan(spec, root_task, task_type)

    def _spec_to_plan(self, spec: PlanSpec, root_task: str, task_type: TaskType) -> Plan:
        """PlanSpec → Plan（依赖 name 引用映射为 id）。"""
        name_to_id: dict[str, str] = {}
        for st in spec.sub_tasks:
            name_to_id[st.name] = f"st_{abs(hash(root_task + st.name)) % 10**8:08d}"

        sub_tasks: list[SubTask] = []
        for st in spec.sub_tasks:
            deps = [name_to_id[d] for d in st.dependencies if d in name_to_id]
            sub_tasks.append(
                SubTask(
                    sub_task_id=name_to_id[st.name],
                    name=st.name,
                    goal=st.goal,
                    order=st.order,
                    dependencies=deps,
                    acceptance_criteria=list(st.acceptance_criteria),
                    allowed_tools=list(st.allowed_tools),
                    failure_strategy=st.failure_strategy,  # 字符串可被枚举接受
                    max_retries=2,
                    steps=self._fallback_steps(st.name, st.allowed_tools),
                )
            )
        order_map = _topo_order(sub_tasks)
        for st in sub_tasks:
            st.order = order_map[st.sub_task_id]
        return Plan(root_task=root_task, task_type=task_type, sub_tasks=sub_tasks)

    # ---------- 校验 ----------

    @staticmethod
    def _fallback_steps(name: str, allowed_tools: list[str]) -> list[Step]:
        """为无显式步骤的子任务注入兜底执行步骤，保证计划永远可推进。

        使用工具白名单中第一个工具（未知则 file_read），参数留空交由
        执行层与失败重规划机制处理，避免子任务无步骤导致执行卡死。
        """
        tool = allowed_tools[0] if allowed_tools else "file_read"
        return [Step(name=f"执行：{name}", action=tool, args={})]

    def _validate_candidate(self, plan: Plan) -> list[str]:
        static = self.static_validator.validate(plan)
        semantic = self.semantic_validator.validate(plan)
        return static.errors + semantic.errors


def _topo_order(sub_tasks: list[SubTask]) -> dict[str, int]:
    """依据依赖关系计算执行顺序（被依赖者 order 更小）。"""
    order_map: dict[str, int] = {}
    visited: set[str] = set()

    def visit(st_id: str) -> None:
        if st_id in visited:
            return
        visited.add(st_id)
        st = next(s for s in sub_tasks if s.sub_task_id == st_id)
        for dep in st.dependencies:
            visit(dep)
        order_map[st_id] = len(order_map)

    for st in sub_tasks:
        visit(st.sub_task_id)
    return order_map
