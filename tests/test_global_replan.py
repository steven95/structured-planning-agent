"""LLM 全局重构真正落地测试。

核心断言：全局重规划时 LLM 重构结果真实替换失败子任务，
成功子任务原样保留，且合并后计划合法（无重复 id / 无悬空依赖）。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structured_planning_agent.engine import PlanningEngine  # noqa: E402
from structured_planning_agent.execution.registry import build_default_registry  # noqa: E402
from structured_planning_agent.execution.tools import Tool, ToolResult  # noqa: E402
from structured_planning_agent.models.entities import (  # noqa: E402
    Plan,
    Step,
    SubTask,
)
from structured_planning_agent.models.enums import (  # noqa: E402
    FailureStrategy,
    TaskStatus,
    TaskType,
)
from structured_planning_agent.replanning.replanner import Replanner  # noqa: E402


class AlwaysFailTool(Tool):
    name = "always_fail"
    description = "恒定失败工具"

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=False, error="恒定失败")


def _partial_plan() -> Plan:
    """构造一个"1 成功 + 1 失败"的部分执行计划。"""
    return Plan(
        root_task="全局重构验证任务",
        task_type=TaskType.GENERIC,
        sub_tasks=[
            SubTask(
                name="前置准备",
                goal="完成前置调研",
                allowed_tools=["file_read"],
                failure_strategy=FailureStrategy.REPLAN_GLOBAL,
                status=TaskStatus.SUCCESS,
                steps=[Step(name="调研", action="file_read", status=TaskStatus.SUCCESS)],
            ),
            SubTask(
                name="核心实现",
                goal="实现核心逻辑",
                allowed_tools=["always_fail"],
                failure_strategy=FailureStrategy.REPLAN_GLOBAL,
                max_retries=0,
                status=TaskStatus.FAILED,
                steps=[
                    Step(name="实现步骤", action="always_fail", status=TaskStatus.FAILED)
                ],
            ),
        ],
    )


def test_llm_global_replan_applied() -> None:
    """全局重构应真正替换失败子任务，保留成功子任务。"""
    engine = PlanningEngine()
    replanner = Replanner(engine.llm_client, engine.generator)
    plan = _partial_plan()
    assert plan.global_replan_count == 0

    status = asyncio.run(
        replanner.global_replan(plan, failure_summary="工具执行失败")
    )

    assert status is True
    assert plan.global_replan_count == 1
    assert plan.version == 2
    assert plan.status.value == "pending"  # 重构后重新待执行

    names = [st.name for st in plan.sub_tasks]
    # 成功子任务保留
    assert "前置准备" in names
    # 失败子任务被 LLM 方案替换（Mock 生成同名重试方案）
    replanned = [st for st in plan.sub_tasks if st.name == "核心实现"]
    assert replanned, "失败子任务应被 LLM 全局重构保留为新方案"
    new_st = replanned[0]
    # Mock 全局重构为失败子任务生成重试方案：goal 标注"重新完成"
    assert new_st.goal and "重新完成" in new_st.goal
    assert new_st.status == TaskStatus.PENDING
    # 成功子任务状态不被破坏
    kept = [st for st in plan.sub_tasks if st.name == "前置准备"][0]
    assert kept.status == TaskStatus.SUCCESS

    # 合并后计划应合法：id 唯一 + 依赖完整 + 无环（重新构造触发校验）
    validated = Plan.model_validate(plan.model_dump(mode="python"))
    assert len(validated.sub_tasks) == len(plan.sub_tasks)
    print(
        f"  [PASS] 全局 LLM 重构落地: {len(plan.sub_tasks)} 个子任务 "
        f"(成功 {len([s for s in plan.sub_tasks if s.status == TaskStatus.SUCCESS])} + 新 {len([s for s in plan.sub_tasks if s.status == TaskStatus.PENDING])})"
    )


def test_llm_global_replan_via_engine_run() -> None:
    """端到端：执行一个含全局重规划失败策略的计划，确认不崩且能推进。"""
    engine = PlanningEngine()
    engine.register_tool(AlwaysFailTool())
    plan = _partial_plan()

    status = engine.run_sync(plan)
    # 恒定失败工具导致最终仍失败，但整条链路（含 LLM 全局重构）应跑通
    assert status.value in ("success", "failed")
    assert plan.global_replan_count >= 1, "应触发至少一次全局重规划"
    assert plan.sub_tasks, "全局重构后子任务不应为空"
    print(f"  [PASS] 端到端全局重构链路跑通: final={status.value}, global_replan={plan.global_replan_count}")


def test_global_replan_budget_exhausted() -> None:
    """全局重规划预算耗尽应抛异常。"""
    engine = PlanningEngine()
    replanner = Replanner(engine.llm_client, engine.generator)
    plan = _partial_plan()
    plan.max_global_replans = 0
    from structured_planning_agent.exceptions import ReplanBudgetExhausted

    try:
        asyncio.run(replanner.global_replan(plan))
        raise AssertionError("预算耗尽应抛异常")
    except ReplanBudgetExhausted:
        pass
    print("  [PASS] 全局重规划预算控制生效")


def main() -> int:
    tests = [
        test_llm_global_replan_applied,
        test_llm_global_replan_via_engine_run,
        test_global_replan_budget_exhausted,
    ]
    failed = 0
    for test in tests:
        try:
            print(f"== {test.__name__} ==")
            test()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  [FAIL] {type(exc).__name__}: {exc}")
    print(f"\n全局重构测试结果: {len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
