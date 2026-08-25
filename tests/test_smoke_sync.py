"""同步化改造后的全链路冒烟测试。

覆盖：
- 模板计划完整执行成功（SUCCESS + 完整事件流）
- 步骤级自动重试路径
- 子任务级 REPLAN_SUBTASK 重规划路径
- checkpoint 持久化与恢复
- 全同步调用无事件循环嵌套报错
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structured_planning_agent.engine import PlanningEngine  # noqa: E402
from structured_planning_agent.execution.registry import ToolRegistry  # noqa: E402
from structured_planning_agent.execution.tools import Tool, ToolResult  # noqa: E402
from structured_planning_agent.models.entities import (  # noqa: E402
    Plan,
    Step,
    SubTask,
)
from structured_planning_agent.models.enums import (  # noqa: E402
    FailureStrategy,
    PlanStatus,
    TaskType,
)
from structured_planning_agent.models.events import EventKind  # noqa: E402


class FlakyTool(Tool):
    """前 fail_until 次调用失败，之后成功。用于验证重试路径。"""

    name = "flaky"
    description = "可控失败工具"

    def __init__(self, fail_until: int = 2) -> None:
        self.calls = 0
        self.fail_until = fail_until

    async def execute(self, **kwargs) -> ToolResult:
        self.calls += 1
        if self.calls <= self.fail_until:
            return ToolResult(success=False, error=f"flaky 第 {self.calls} 次失败")
        return ToolResult(success=True, output=f"ok#{self.calls}")


class AlwaysFailTool(Tool):
    """恒定失败工具。用于验证重规划路径。"""

    name = "always_fail"
    description = "恒定失败工具"

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=False, error="恒定失败")


def _engine_with(tools: list[Tool]) -> PlanningEngine:
    engine = PlanningEngine()
    for tool in tools:
        engine.register_tool(tool)
    return engine


def test_template_success_and_events() -> None:
    """模板计划完整执行成功，事件流完整，状态正确。"""
    engine = PlanningEngine()
    plan = engine.create_plan("编写并验证一个冒烟测试", TaskType.GENERIC)
    assert len(plan.sub_tasks) >= 1
    events: list[str] = []
    engine.subscribe(lambda e: events.append(e.kind.value))

    status = engine.run_sync(plan)

    assert status == PlanStatus.SUCCESS, f"最终状态异常: {status}"
    assert plan.status == PlanStatus.SUCCESS
    # 完整事件流：启动 -> 子任务/步骤 -> 完成
    assert events[0] == EventKind.PLAN_STARTED.value
    assert EventKind.PLAN_COMPLETED.value in events
    assert EventKind.SUBTASK_COMPLETED.value in events
    assert EventKind.STEP_SUCCEEDED.value in events
    print("  [PASS] 模板计划执行成功，事件流完整:", len(events), "个事件")


def test_step_retry_path() -> None:
    """步骤失败后自动重试直到成功。"""
    tool = FlakyTool(fail_until=2)
    engine = _engine_with([tool])
    plan = Plan(
        root_task="重试验证",
        sub_tasks=[
            SubTask(
                name="重试",
                goal="验证步骤级重试",
                allowed_tools=["flaky"],
                failure_strategy=FailureStrategy.REPLAN_SUBTASK,
                steps=[
                    Step(
                        name="flaky 步骤",
                        action="flaky",
                        max_retries=3,
                        timeout=30,
                    )
                ],
            )
        ],
    )
    events: list[str] = []
    engine.subscribe(lambda e: events.append(e.kind.value))

    status = engine.run_sync(plan)

    assert status == PlanStatus.SUCCESS
    assert tool.calls == 3  # 失败2次 + 成功1次
    step = plan.sub_tasks[0].steps[0]
    assert step.status.name == "SUCCESS"
    assert EventKind.STEP_RETRYING.value in events
    print(f"  [PASS] 步骤级重试：3 次调用后成功，触发重试事件")


def test_subtask_replan_path() -> None:
    """恒定失败触发子任务级重规划（REPLAN_SUBTASK 事件）。"""
    engine = _engine_with([AlwaysFailTool()])
    plan = Plan(
        root_task="重规划验证",
        sub_tasks=[
            SubTask(
                name="恒败",
                goal="验证子任务重规划",
                allowed_tools=["always_fail"],
                failure_strategy=FailureStrategy.REPLAN_SUBTASK,
                max_retries=1,
                steps=[
                    Step(name="失败步骤", action="always_fail", max_retries=0)
                ],
            )
        ],
    )
    events: list[str] = []
    engine.subscribe(lambda e: events.append(e.kind.value))

    status = engine.run_sync(plan)

    # Mock 重规划返回合法步骤，替换后再次失败 -> 预算耗尽 -> 子任务 FAILED -> 计划 FAILED
    assert status in (PlanStatus.FAILED, PlanStatus.SUCCESS)
    assert EventKind.REPLAN_SUBTASK.value in events
    print(f"  [PASS] 子任务重规划触发，重规划事件已发出 (final={status.value})")


def test_checkpoint_roundtrip() -> None:
    """执行完成后 checkpoint 可加载，plan_id 一致。"""
    engine = PlanningEngine()
    plan = engine.create_plan("持久化验证", TaskType.DOCUMENT)
    status = engine.run_sync(plan)
    assert status in (PlanStatus.SUCCESS, PlanStatus.FAILED)

    plan_ids = engine.list_plans()
    assert plan.plan_id in plan_ids, f"checkpoint 未落盘: {plan_ids}"

    loaded = engine.load_plan(plan.plan_id)
    assert loaded.plan_id == plan.plan_id
    assert len(loaded.sub_tasks) == len(plan.sub_tasks)
    print(f"  [PASS] checkpoint 落盘并恢复成功: {plan.plan_id}")


def test_no_loop_error_on_all_types() -> None:
    """所有任务类型均能终结，无事件循环嵌套报错、无卡死。"""
    for task_type in (TaskType.GENERIC, TaskType.DOCUMENT, TaskType.CODING):
        engine = PlanningEngine()
        plan = engine.create_plan(f"{task_type.value} 冒烟", task_type)
        status = engine.run_sync(plan)
        assert status in (PlanStatus.SUCCESS, PlanStatus.FAILED)
        assert plan.sub_tasks, f"{task_type.value} 未生成子任务"
        print(f"  [PASS] {task_type.value} 终结于 {status.value}")


def main() -> int:
    tests = [
        test_template_success_and_events,
        test_step_retry_path,
        test_subtask_replan_path,
        test_checkpoint_roundtrip,
        test_no_loop_error_on_all_types,
    ]
    failed = 0
    for test in tests:
        try:
            print(f"== {test.__name__} ==")
            test()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  [FAIL] {type(exc).__name__}: {exc}")
    print(f"\n冒烟测试结果: {len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
