"""LLM 结构化输出 Schema 与提示词构造。

所有让 LLM 产出的结构化结果都在此集中定义 Prompt，保证：
- 输出约束明确（JSON schema / 枚举白名单）
- 校验失败时可定位到具体字段
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class StepSpec(BaseModel):
    """LLM 生成的步骤描述。"""

    name: str = Field(description="步骤名，简洁的动作描述")
    action: str = Field(description="工具名，必须来自给定的工具白名单")
    args: dict[str, object] = Field(default_factory=dict, description="工具参数")
    timeout: float | None = Field(default=None, description="可选超时秒数")


class SubTaskSpec(BaseModel):
    """LLM 生成的子任务描述。"""

    name: str = Field(description="子任务名")
    goal: str | None = Field(default=None, description="子任务目标（约束重规划不改目标）")
    order: int = Field(description="执行顺序，从 1 开始")
    dependencies: list[str] = Field(
        default_factory=list, description="依赖的子任务名（须与其它子任务 name 匹配）"
    )
    acceptance_criteria: list[str] = Field(description="验收标准，至少一条")
    allowed_tools: list[str] = Field(description="工具白名单")
    failure_strategy: str = Field(
        default="replan_subtask",
        description="枚举之一: retry / skip / replan_subtask / replan_global",
    )


class PlanSpec(BaseModel):
    """LLM 生成的完整计划。"""

    root_task: str
    task_type: str
    sub_tasks: list[SubTaskSpec]


class ValidationVerdict(BaseModel):
    """语义校验结论。"""

    valid: bool
    errors: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


PLAN_GENERATION_PROMPT = """你是一个严谨的任务规划器。请基于固定模板骨架，为给定任务生成结构化执行计划。

【模板骨架】（必须保留，可扩充细节）
{subtasks_template}

【约束】
1. 输出必须是合法 JSON，结构为: {schema}
2. 每个子任务必须设置至少一条验收标准（可量化、可验证）
3. allowed_tools 只能从工具白名单中选择: {tools}
4. failure_strategy 只能是: {strategies}
5. 步骤 action 只能使用白名单内工具
6. 子任务间可通过 dependencies 表达依赖（按 name 引用）
7. 不要规划模板骨架之外的额外子任务层级，保持扁平
"""

REPLAN_SUBTASK_PROMPT = """你是任务重规划器。某个子任务执行失败，请在【不改变子任务目标与工具白名单】的前提下，重写该子任务的执行步骤。

【子任务原目标】{goal}
【工具白名单】{allowed_tools}
【失败原因】{failure_reason}
【历史已成功步骤】{success_steps}

输出 JSON: {{"steps": [{{"name": str, "action": str, "args": dict, "timeout": float|None}}]}}
要求：步骤必须能直接交给对应工具执行，避免含糊表述。
"""

REPLAN_GLOBAL_PROMPT = """你是任务重规划器。当前计划部分子任务失败，请基于【已完成成果】重新规划剩余部分，保持总体目标不变。

【根任务】{root_task}
【已完成子任务】
{success_tasks}

【失败子任务与原因】
{failed_tasks}

输出 JSON，结构与计划生成一致: {schema}
要求：已完成子任务必须原样保留（视为既定事实），只能调整失败部分与后续部分。
"""

SEMANTIC_VALIDATION_PROMPT = """请对以下任务计划做语义合理性校验，检查：
1. 子任务顺序是否符合常理（前置调研应在实现之前）
2. 验收标准是否可量化、可验证
3. 工具选择是否与任务描述匹配（如写文件任务用 file_write）
4. 依赖关系是否合理

【根任务】{root_task}
【计划】{plan_json}

只输出 JSON: {{"valid": bool, "errors": [str], "suggestions": [str]}}
"""
