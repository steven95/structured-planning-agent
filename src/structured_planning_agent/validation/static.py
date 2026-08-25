"""第一层校验：静态结构校验，纯代码实现，零 LLM 调用。"""

from __future__ import annotations

from dataclasses import dataclass, field

from structured_planning_agent.models.entities import Plan


@dataclass
class ValidationReport:
    """校验结果报告。"""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def merge(self, other: "ValidationReport") -> "ValidationReport":
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.ok = self.ok and other.ok
        return self


class StaticValidator:
    """静态结构校验器：校验工具合法性 / 验收标准 / 依赖 / 顺序等。"""

    def __init__(self, available_tools: list[str] | None = None) -> None:
        self.available_tools: set[str] = set(available_tools or [])

    def validate(self, plan: Plan) -> ValidationReport:
        report = ValidationReport(ok=True)
        st_ids = {st.sub_task_id for st in plan.sub_tasks}

        # 1. 计划非空
        if not plan.sub_tasks:
            report.errors.append("计划不包含任何子任务")
            report.ok = False
            return report

        # 2. 子任务工具白名单合法性
        for st in plan.sub_tasks:
            for tool in st.allowed_tools:
                if self.available_tools and tool not in self.available_tools:
                    report.errors.append(
                        f"子任务[{st.name}]包含未注册工具: {tool}"
                    )
            # 步骤使用的 action 也必须在白名单或注册表内
            for step in st.steps:
                if (
                    self.available_tools
                    and st.allowed_tools
                    and step.action not in st.allowed_tools
                ):
                    report.errors.append(
                        f"子任务[{st.name}]步骤[{step.name}]使用工具 {step.action} "
                        f"超出白名单 {st.allowed_tools}"
                    )

        # 3. 验收标准非空
        for st in plan.sub_tasks:
            if not st.acceptance_criteria:
                report.errors.append(f"子任务[{st.name}]未设置验收标准")

        # 4. 依赖存在性（循环依赖由 Plan 模型构造时拦截）
        for st in plan.sub_tasks:
            for dep in st.dependencies:
                if dep not in st_ids:
                    report.errors.append(
                        f"子任务[{st.name}]依赖不存在的任务: {dep}"
                    )

        # 5. 顺序一致性告警：依赖的 order 应小于被依赖方
        order_map = {st.sub_task_id: st.order for st in plan.sub_tasks}
        for st in plan.sub_tasks:
            for dep in st.dependencies:
                if dep in order_map and order_map[dep] >= st.order:
                    report.warnings.append(
                        f"子任务[{st.name}]依赖 {dep} 但 order 未保证前置"
                    )

        report.ok = not report.errors
        return report
