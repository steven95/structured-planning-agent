"""记忆层：经验沉淀与语义检索（向量化），可平滑切换后端。

- VectorMemoryBackend：本地哈希特征向量 + 余弦检索，零外部依赖
- InMemoryBackend：保留的进程内兜底实现
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from structured_planning_agent.models.entities import Plan
from structured_planning_agent.models.enums import PlanStatus, TaskType
from structured_planning_agent.memory.vector import VectorStore, embed_text


@dataclass
class PlanTrajectory:
    """一次计划执行的轨迹摘要。"""

    plan_id: str
    root_task: str
    task_type: TaskType
    status: PlanStatus
    version: int
    steps_total: int
    steps_done: int
    global_replan_count: int = 0
    tags: list[str] = field(default_factory=list)


class MemoryBackend(ABC):
    """记忆后端接口：按语义检索历史轨迹。"""

    @abstractmethod
    def query(
        self,
        root_task: str | None = None,
        task_type: TaskType | None = None,
        limit: int = 10,
    ) -> list[PlanTrajectory]:
        """按任务描述语义检索历史轨迹；root_task 为空时按时间倒序返回。"""

    @abstractmethod
    def save(self, trajectory: PlanTrajectory) -> None:
        """沉淀一条轨迹。"""


class InMemoryBackend(MemoryBackend):
    """进程内内存实现（无向量检索，仅时间倒序）。"""

    def __init__(self) -> None:
        self._items: list[PlanTrajectory] = []

    def query(
        self,
        root_task: str | None = None,
        task_type: TaskType | None = None,
        limit: int = 10,
    ) -> list[PlanTrajectory]:
        items = [t for t in self._items if t.status == PlanStatus.SUCCESS]
        if task_type is not None:
            items = [t for t in items if t.task_type == task_type]
        return items[-limit:]

    def save(self, trajectory: PlanTrajectory) -> None:
        self._items.append(trajectory)


class VectorMemoryBackend(MemoryBackend):
    """基于本地哈希特征向量的语义记忆后端，可持久化到 JSON 文件。

    默认过滤为非成功轨迹（只有成功经验值得复用）；可用 include_failed 覆盖。
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        include_failed: bool = False,
    ) -> None:
        self._store = VectorStore(path)
        self._include_failed = include_failed

    def __len__(self) -> int:
        return len(self._store)

    def query(
        self,
        root_task: str | None = None,
        task_type: TaskType | None = None,
        limit: int = 10,
    ) -> list[PlanTrajectory]:
        if not root_task:
            return self._recent(task_type=task_type, limit=limit)
        filter_meta: dict[str, object] = {}
        if task_type is not None:
            filter_meta["task_type"] = task_type.value
        if not self._include_failed:
            filter_meta["status"] = PlanStatus.SUCCESS.value
        records = self._store.search(
            embed_text(root_task),
            top_k=max(limit, 1),
            filter_meta=filter_meta,
        )
        return [self._to_trajectory(r.metadata) for r in records]

    def save(self, trajectory: PlanTrajectory) -> None:
        text = " ".join([trajectory.root_task, " ".join(trajectory.tags)])
        self._store.add(
            embed_text(text),
            metadata={
                "doc_id": trajectory.plan_id,
                "root_task": trajectory.root_task,
                "task_type": trajectory.task_type.value,
                "status": trajectory.status.value,
                "version": trajectory.version,
                "steps_total": trajectory.steps_total,
                "steps_done": trajectory.steps_done,
                "global_replan_count": trajectory.global_replan_count,
                "tags": trajectory.tags,
            },
        )

    def _recent(
        self, task_type: TaskType | None = None, limit: int = 10
    ) -> list[PlanTrajectory]:
        filter_meta: dict[str, object] = {}
        if task_type is not None:
            filter_meta["task_type"] = task_type.value
        if not self._include_failed:
            filter_meta["status"] = PlanStatus.SUCCESS.value
        records = self._store.search(
            [0.0] * 512,  # 零向量：相似度无效，仅靠过滤取全量后倒序
            top_k=10000,
            filter_meta=filter_meta,
        )
        return [self._to_trajectory(r.metadata) for r in records][-limit:]

    @staticmethod
    def _to_trajectory(meta: dict[str, object]) -> PlanTrajectory:
        return PlanTrajectory(
            plan_id=str(meta.get("doc_id", "")),
            root_task=str(meta.get("root_task", "")),
            task_type=TaskType(str(meta.get("task_type", "generic"))),
            status=PlanStatus(str(meta.get("status", "success"))),
            version=int(meta.get("version", 1)),
            steps_total=int(meta.get("steps_total", 0)),
            steps_done=int(meta.get("steps_done", 0)),
            global_replan_count=int(meta.get("global_replan_count", 0)),
            tags=list(meta.get("tags", []) or []),
        )


def trajectory_from_plan(plan: Plan) -> PlanTrajectory:
    """从计划提取轨迹摘要（含简单关键词标签）。"""
    steps_total = sum(len(st.steps) for st in plan.sub_tasks)
    steps_done = sum(
        1
        for st in plan.sub_tasks
        for s in st.steps
        if s.status.value in ("success", "skipped")
    )
    tags = _extract_tags(plan.root_task)
    return PlanTrajectory(
        plan_id=plan.plan_id,
        root_task=plan.root_task,
        task_type=plan.task_type,
        status=plan.status,
        version=plan.version,
        steps_total=steps_total,
        steps_done=steps_done,
        global_replan_count=plan.global_replan_count,
        tags=tags,
    )


def _extract_tags(root_task: str, max_tags: int = 6) -> list[str]:
    """从根任务描述提取关键词标签（中文 bigram + 英文词）。"""
    from structured_planning_agent.memory.vector import tokenize

    tokens = tokenize(root_task)
    # 去重保序，优先取靠前的高频语义片段
    seen: set[str] = set()
    tags: list[str] = []
    for tok in tokens:
        if tok in seen:
            continue
        seen.add(tok)
        tags.append(tok)
        if len(tags) >= max_tags:
            break
    return tags


def build_memory_backend(path: str | Path | None = None) -> MemoryBackend:
    """按配置构建记忆后端；未指定路径时使用向量化内存后端。"""
    if path is not None:
        return VectorMemoryBackend(path)
    return VectorMemoryBackend()
