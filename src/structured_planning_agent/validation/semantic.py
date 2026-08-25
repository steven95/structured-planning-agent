"""第二层校验：语义合理性校验（LLM 轻量判读）。

LLM 只输出对错 + 原因，不做任何计划修改。
无 LLM 或 LLM 失败时：默认放行并记录告警（保守策略，不让语义校验阻塞执行）。
"""

from __future__ import annotations

import logging

from structured_planning_agent.llm import ChatMessage, LLMClient
from structured_planning_agent.llm.schemas import (
    SEMANTIC_VALIDATION_PROMPT,
    ValidationVerdict,
)
from structured_planning_agent.models.entities import Plan
from structured_planning_agent.validation.static import ValidationReport

logger = logging.getLogger("spa.validation")


class SemanticValidator:
    """基于 LLM 的语义合理性校验。"""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm = llm_client

    def validate(self, plan: Plan) -> ValidationReport:
        report = ValidationReport(ok=True)
        if self._llm is None:
            report.warnings.append("未配置 LLM，语义校验已跳过（保守放行）")
            return report
        try:
            resp = self._call(plan)
            parsed = resp.parsed or {}
            if not parsed:
                report.warnings.append("LLM 语义校验返回无法解析，已保守放行")
                return report
            if not parsed.get("valid"):
                report.ok = False
                report.errors.extend(parsed.get("errors") or [])
            report.warnings.extend(parsed.get("suggestions") or [])
        except Exception as exc:  # noqa: BLE001
            logger.warning("语义校验异常，已保守放行: %s", exc)
            report.warnings.append(f"语义校验异常: {exc}")
        return report

    def _call(self, plan: Plan):
        assert self._llm is not None
        prompt = SEMANTIC_VALIDATION_PROMPT.format(
            root_task=plan.root_task,
            plan_json=plan.model_dump_json(),
        )
        return self._llm.complete(
            [ChatMessage(role="system", content=prompt)],
            response_schema=ValidationVerdict,
        )
