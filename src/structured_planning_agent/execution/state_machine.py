"""状态机：事件驱动状态流转，纯符号逻辑，LLM 不干预常规状态变更。"""

from __future__ import annotations

from typing import Optional

from structured_planning_agent.models.entities import Plan, Step, SubTask
from structured_planning_agent.models.enums import PlanStatus, TaskStatus


class PlanStateMachine:
    """计划状态机：驱动 Step / SubTask / Plan 三级状态流转。"""

    def __init__(self, plan: Plan) -> None:
        self.plan = plan

    # ---------- 可执行性判定 ----------

    def get_runnable_subtasks(self) -> list[SubTask]:
        """获取依赖全部满足、且仍处于待执行状态的子任务。"""
        st_map = self.plan.subtask_map()
        runnable: list[SubTask] = []
        for st in self.plan.sub_tasks:
            if st.status != TaskStatus.PENDING:
                continue
            deps_ok = all(
                st_map[dep].status == TaskStatus.SUCCESS
                for dep in st.dependencies
                if dep in st_map
            )
            if deps_ok:
                runnable.append(st)
        return runnable

    def get_blocked_subtasks(self) -> list[SubTask]:
        """返回因依赖失败而无法推进的子任务。"""
        st_map = self.plan.subtask_map()
        blocked: list[SubTask] = []
        for st in self.plan.sub_tasks:
            if st.status != TaskStatus.PENDING:
                continue
            if any(
                st_map[dep].status == TaskStatus.FAILED
                for dep in st.dependencies
                if dep in st_map
            ):
                blocked.append(st)
        return blocked

    # ---------- Step 流转 ----------

    def next_step(self, sub_task_id: str) -> Optional[Step]:
        """获取子任务下一个待执行步骤（并发场景由 runner 串行保护）。"""
        st = self.plan.get_subtask(sub_task_id)
        return st.runnable_step() if st else None

    def begin_step(self, step: Step) -> None:
        step.mark_running()

    def finish_step(self, step: Step, success: bool, result: str | None = None) -> TaskStatus:
        """步骤执行结束：更新步骤状态并联动评估所属子任务。"""
        if success:
            step.mark_success(result)
        else:
            step.mark_failed(result or step.error)
        st = self.find_subtask_by_step(step.step_id)
        if st is not None:
            return st.evaluate()
        return TaskStatus.PENDING

    def find_subtask_by_step(self, step_id: str) -> Optional[SubTask]:
        for st in self.plan.sub_tasks:
            if any(s.step_id == step_id for s in st.steps):
                return st
        return None

    # ---------- SubTask 流转 ----------

    def begin_subtask(self, st: SubTask) -> None:
        if st.status == TaskStatus.PENDING:
            st.status = TaskStatus.RUNNING

    def evaluate_subtask(self, st: SubTask) -> TaskStatus:
        return st.evaluate()

    # ---------- Plan 流转 ----------

    def start_plan(self) -> None:
        if self.plan.status == PlanStatus.PENDING:
            self.plan.status = PlanStatus.RUNNING

    def evaluate_plan(self) -> PlanStatus:
        return self.plan.evaluate_plan()

    @property
    def is_done(self) -> bool:
        return self.plan.status in (PlanStatus.SUCCESS, PlanStatus.FAILED)

    def is_success(self) -> bool:
        return self.plan.status == PlanStatus.SUCCESS
