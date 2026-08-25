"""多 Agent 协作测试：管线模式与分工并行模式全链路跑通。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structured_planning_agent.agents import (  # noqa: E402
    AgentStatus,
    CollaborationMode,
    ExecutorAgent,
    Orchestrator,
    PlannerAgent,
    ReviewerAgent,
)
from structured_planning_agent.models.enums import TaskType  # noqa: E402


def test_pipeline_collaboration() -> None:
    """管线模式：planner → executor → reviewer 顺序接力。"""
    orch = Orchestrator()
    report = orch.run("编写并验证一个冒烟测试", TaskType.GENERIC, CollaborationMode.PIPELINE)

    roles = [r.agent_name for r in report.results]
    assert roles == ["planner", "executor", "reviewer"], f"角色顺序异常: {roles}"
    assert report.overall_status == AgentStatus.OK
    assert all(r.status == AgentStatus.OK for r in report.results)
    assert len(report.messages) == 3
    print(f"  [PASS] 管线协作 3 角色全通: {report.render().splitlines()[3]}")


def test_fan_out_collaboration() -> None:
    """分工模式：规划后并行分发多个 executor，再汇总评审。"""
    orch = Orchestrator()
    report = orch.run("整理开发文档", TaskType.DOCUMENT, CollaborationMode.FAN_OUT)

    roles = [r.agent_name for r in report.results]
    assert roles[0] == "planner"
    assert roles[-1] == "reviewer"
    executors = [r for r in report.results if r.agent_name == "executor"]
    assert len(executors) >= 2, f"分工应产生多个执行结果: {len(executors)}"
    assert report.overall_status in (AgentStatus.OK, AgentStatus.PARTIAL)
    print(f"  [PASS] 分工协作: {len(executors)} 个 executor 并行执行并汇总")


def test_single_agent_closed_loop() -> None:
    """单个 Agent 独立闭环可用。"""
    agent = ExecutorAgent()
    res = agent.execute("执行一次简单任务", TaskType.GENERIC)
    assert res.agent_name == "executor"
    assert res.status in (AgentStatus.OK, AgentStatus.PARTIAL)
    assert res.data.get("plan_id"), "执行结果应含 plan_id"
    print(f"  [PASS] ExecutorAgent 独立闭环: {res.summary}")


def test_planner_agent_produces_plan() -> None:
    """PlannerAgent 应产出结构化计划。"""
    agent = PlannerAgent()
    res = agent.execute("规划一个数据分析任务", TaskType.CODING)
    assert res.status == AgentStatus.OK
    plan = res.data.get("plan")
    assert plan and plan.get("sub_tasks"), "规划结果应含子任务"
    print(f"  [PASS] PlannerAgent 产出计划: {res.summary}")


def main() -> int:
    tests = [
        test_pipeline_collaboration,
        test_fan_out_collaboration,
        test_single_agent_closed_loop,
        test_planner_agent_produces_plan,
    ]
    failed = 0
    for test in tests:
        try:
            print(f"== {test.__name__} ==")
            test()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  [FAIL] {type(exc).__name__}: {exc}")
    print(f"\n多 Agent 协作测试结果: {len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
