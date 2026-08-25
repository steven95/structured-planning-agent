"""CLI 入口：spa 命令。

用法示例：
    spa plan "实现加法工具并测试" --type coding --run
    spa list
    spa status <plan_id>
    spa resume <plan_id> --run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from structured_planning_agent.agents import CollaborationMode, Orchestrator
from structured_planning_agent.config import get_settings
from structured_planning_agent.engine import PlanningEngine
from structured_planning_agent.models.enums import TaskType


def _task_type(value: str) -> TaskType:
    try:
        return TaskType(value.lower())
    except ValueError:
        allowed = ", ".join(t.value for t in TaskType)
        raise argparse.ArgumentTypeError(f"未知类型 {value}，可选: {allowed}")


def _print_plan(engine: PlanningEngine, plan_id: str | None = None) -> None:
    if plan_id:
        engine.load_plan(plan_id)
    status = engine.get_status()
    if not status:
        print("无计划")
        return
    print(f"计划: {status['plan_id']}  [{status['task_type']}] v{status['version']}")
    print(f"目标: {status['root_task']}")
    print(f"状态: {status['status']} | 全局重规划 {status['global_replan_count']}/{status['max_global_replans']}")
    print("-" * 64)
    for st in status["subtasks"]:
        done = st["steps_done"]
        total = st["steps_total"]
        bar = "#" * done + "-" * (total - done) if total else "(无步骤)"
        print(f"  [{st['status']:<10}] {st['name']}  {bar}  {done}/{total}")


async def _cmd_plan(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = PlanningEngine(settings)
    try:
        plan = engine.create_plan(args.task, args.type)
        print(f"计划已生成: {plan.plan_id}")
        _print_plan(engine)
        if args.run:
            print("\n开始执行...")
            status = await engine.run(plan)
            print(f"\n执行完成: {status.value}")
            _print_plan(engine)
    finally:
        engine.close()
    return 0


async def _cmd_status(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = PlanningEngine(settings)
    try:
        _print_plan(engine, args.plan_id)
    finally:
        engine.close()
    return 0


async def _cmd_list(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = PlanningEngine(settings)
    try:
        ids = engine.list_plans()
        if not ids:
            print("暂无已保存计划")
            return 0
        for pid in ids:
            print(pid)
    finally:
        engine.close()
    return 0


async def _cmd_resume(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = PlanningEngine(settings)
    try:
        plan = engine.load_plan(args.plan_id)
        print(f"已恢复计划: {plan.plan_id} [状态 {plan.status.value}]")
        if args.run:
            status = await engine.run(plan)
            print(f"\n执行完成: {status.value}")
            _print_plan(engine)
        else:
            _print_plan(engine)
    finally:
        engine.close()
    return 0


async def _cmd_agents(args: argparse.Namespace) -> int:
    """多 Agent 协作：管线 / 分工两种模式。"""
    mode = CollaborationMode(args.mode)
    orchestrator = Orchestrator()
    report = orchestrator.run(args.task, args.type, mode=mode)
    print(report.render())
    print("-" * 64)
    for res in report.results:
        print(f"[{res.status.value}] {res.agent_name}: {res.summary}")
        if args.verbose and res.data:
            print(json.dumps(res.data, ensure_ascii=False, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spa", description="结构化规划引擎 Agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="创建并（可选）执行计划")
    p_plan.add_argument("task", help="根任务描述")
    p_plan.add_argument("--type", type=_task_type, default=TaskType.GENERIC, help="任务类型")
    p_plan.add_argument("--run", action="store_true", help="生成后立即执行")
    p_plan.add_argument("--json", action="store_true", help="输出 JSON")
    p_plan.set_defaults(func=_cmd_plan)

    p_status = sub.add_parser("status", help="查看计划状态")
    p_status.add_argument("plan_id")
    p_status.set_defaults(func=_cmd_status)

    p_list = sub.add_parser("list", help="列出已保存计划")
    p_list.set_defaults(func=_cmd_list)

    p_resume = sub.add_parser("resume", help="恢复计划")
    p_resume.add_argument("plan_id")
    p_resume.add_argument("--run", action="store_true", help="恢复后继续执行")
    p_resume.set_defaults(func=_cmd_resume)

    p_agents = sub.add_parser("agents", help="多 Agent 协作执行")
    p_agents.add_argument("task", help="根任务描述")
    p_agents.add_argument("--type", type=_task_type, default=TaskType.GENERIC, help="任务类型")
    p_agents.add_argument(
        "--mode",
        choices=[m.value for m in CollaborationMode],
        default=CollaborationMode.PIPELINE.value,
        help="协作模式: pipeline(管线) / fan_out(分工并行, 注意是 fan_out 不是 fanout)",
    )
    p_agents.add_argument("--verbose", action="store_true", help="输出各 Agent 完整数据")
    p_agents.set_defaults(func=_cmd_agents)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(args.func(args))
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
