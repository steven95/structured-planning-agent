"""确定性 Mock LLM 客户端。

用途：
- 无 API Key 时引擎仍可完整跑通（计划生成 / 执行 / 校验 / 重规划）
- 单元测试中隔离外部依赖
- 输出结构完全合法，可被真实客户端无痛替换
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from structured_planning_agent.llm import ChatMessage, LLMClient, LLMResponse
from structured_planning_agent.llm.schemas import (
    PLAN_GENERATION_PROMPT,
    PlanSpec,
    REPLAN_GLOBAL_PROMPT,
    REPLAN_SUBTASK_PROMPT,
    SEMANTIC_VALIDATION_PROMPT,
    SubTaskSpec,
    ValidationVerdict,
)


class MockLLMClient(LLMClient):
    """确定性回显客户端：按请求的 response_schema 返回合法空壳结构。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        self.calls.append({"messages": messages, "schema": response_schema})
        system_text = next(
            (m.content for m in messages if m.role == "system"), ""
        )

        if response_schema is ValidationVerdict:
            verdict = ValidationVerdict(valid=True, errors=[])
            return LLMResponse(
                content=verdict.model_dump_json(),
                parsed=verdict.model_dump(),
            )

        if response_schema is PlanSpec:
            if "重新规划剩余部分" in system_text:
                # 全局重规划：为每个失败子任务生成重试方案
                plan = self._build_global_replan_spec(system_text)
            else:
                # 计划生成：尝试从 system prompt 提取模板骨架，实例化为合法计划
                plan = self._build_plan_spec(system_text)
            return LLMResponse(
                content=plan.model_dump_json(), parsed=plan.model_dump()
            )

        # 子任务级重规划：返回基于工具白名单的合法重写步骤
        if "重写该子任务的执行步骤" in system_text:
            steps = self._build_replan_steps(system_text)
            return LLMResponse(
                content=json.dumps({"steps": steps}, ensure_ascii=False),
                parsed={"steps": steps},
            )

        # 兜底：回显一个空 schema 实例
        if response_schema is not None:
            instance = response_schema()
            return LLMResponse(
                content=instance.model_dump_json(),
                parsed=instance.model_dump(),
            )
        return LLMResponse(content="{}", parsed={})

    @staticmethod
    def _build_global_replan_spec(system_text: str) -> PlanSpec:
        """从全局重规划提示词解析失败子任务列表，为每个生成重试方案。

        失败子任务行形如: - 子任务名: 失败原因
        重试子任务保留名称与目标，使用通用白名单工具，保证可执行性。
        """
        root_task = "未命名任务"
        for line in system_text.splitlines():
            line = line.strip()
            if line.startswith("【根任务】"):
                root_task = line.split("】", 1)[1].strip()
                break
        failed_names: list[str] = []
        in_failed = False
        for line in system_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("【失败子任务与原因】"):
                in_failed = True
                # 兼容标题行内直接跟列表项的情况
                rest = stripped.split("】", 1)[1].strip()
                if rest.startswith("- "):
                    name = rest[2:].split(":", 1)[0].strip()
                    if name:
                        failed_names.append(name)
                continue
            if stripped.startswith("输出 JSON"):
                break
            if in_failed and stripped.startswith("- "):
                name = stripped[2:].split(":", 1)[0].strip()
                if name:
                    failed_names.append(name)
        if not failed_names:
            failed_names = ["完成剩余工作"]
        sts = [
            SubTaskSpec(
                name=name,
                goal=f"重新完成：{name}",
                order=i + 1,
                dependencies=[],
                acceptance_criteria=[f"{name} 重做完成并可验证"],
                allowed_tools=["file_read"],
                failure_strategy="replan_subtask",
            )
            for i, name in enumerate(failed_names)
        ]
        return PlanSpec(root_task=root_task, task_type="generic", sub_tasks=sts)

    @staticmethod
    def _build_replan_steps(system_text: str) -> list[dict[str, Any]]:
        """从子任务重规划提示词解析工具白名单，构造合法重写步骤。"""
        tools: list[str] = []
        for line in system_text.splitlines():
            line = line.strip()
            if line.startswith("【工具白名单】"):
                tools = [
                    t.strip()
                    for t in line.split("】", 1)[1].split(",")
                    if t.strip()
                ]
                break
        tool = tools[0] if tools else "echo"
        return [
            {
                "name": "重规划后的执行步骤",
                "action": tool,
                "args": {},
                "timeout": None,
            }
        ]

    @staticmethod
    def _build_plan_spec(system_text: str) -> PlanSpec:
        """从提示词里抓模板子任务骨架（name + allowed_tools 行）。"""
        root_task = "未命名任务"
        task_type = "generic"
        sts: list[SubTaskSpec] = []
        for line in system_text.splitlines():
            line = line.strip()
            if line.startswith("【根任务】"):
                root_task = line.split("】", 1)[1].strip()
            if line.startswith("【任务类型】"):
                task_type = line.split("】", 1)[1].strip()
            if "{\"name\"" in line or ("name" in line and "tools" in line):
                continue
        # 模板骨架通常形如: - name: xxx | tools: a,b
        for line in system_text.splitlines():
            line = line.strip().lstrip("-").strip()
            if not line.startswith("name:"):
                continue
            parts = dict(
                kv.split(":", 1)
                for kv in line.split("|")
                if ":" in kv
            )
            name = parts.get("name", "子任务").strip()
            tools = [
                t.strip()
                for t in parts.get("tools", "").strip().split(",")
                if t.strip()
            ] or ["file_read"]
            sts.append(
                SubTaskSpec(
                    name=name,
                    goal=f"完成：{name}",
                    order=len(sts) + 1,
                    dependencies=[],
                    acceptance_criteria=[f"{name} 完成并可验证"],
                    allowed_tools=tools,
                    failure_strategy="replan_subtask",
                )
            )
        if not sts:
            sts.append(
                SubTaskSpec(
                    name="执行根任务",
                    goal=root_task,
                    order=1,
                    dependencies=[],
                    acceptance_criteria=["根任务完成并可验证"],
                    allowed_tools=["file_read"],
                    failure_strategy="replan_subtask",
                )
            )
        for i, st in enumerate(sts):
            if i > 0:
                st.dependencies = [sts[i - 1].name]
        return PlanSpec(root_task=root_task, task_type=task_type, sub_tasks=sts)


# 供复用的提示词常量标注，避免未使用告警
__all__ = [
    "MockLLMClient",
    "PLAN_GENERATION_PROMPT",
    "REPLAN_SUBTASK_PROMPT",
    "REPLAN_GLOBAL_PROMPT",
    "SEMANTIC_VALIDATION_PROMPT",
]
