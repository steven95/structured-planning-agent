"""计划持久化：checkpoint 保存 / 断点恢复。

- 原子写（临时文件 + rename），防止写入中断损坏
- JSON 序列化，兼容跨进程 / 跨版本
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

from structured_planning_agent.exceptions import PlanNotResumable
from structured_planning_agent.models.entities import Plan
from structured_planning_agent.models.enums import PlanStatus, TaskType

logger = logging.getLogger("spa.store")


class PlanStore:
    """基于 JSON 文件的计划存储。"""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, plan_id: str) -> Path:
        safe = plan_id.replace("/", "_").replace("\\", "_")
        return self.directory / f"{safe}.json"

    def save(self, plan: Plan) -> str:
        """保存计划快照，返回文件路径。"""
        path = self._path(plan.plan_id)
        payload = plan.model_dump(mode="json")
        fd, tmp = tempfile.mkstemp(dir=str(self.directory), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        logger.debug("计划[%s] 已持久化到 %s", plan.plan_id, path)
        return str(path)

    def load(self, plan_id: str) -> Plan:
        """加载计划。"""
        path = self._path(plan_id)
        if not path.exists():
            raise PlanNotResumable(f"计划不存在: {plan_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        plan = Plan.model_validate(data)
        return plan

    def list_ids(self) -> list[str]:
        return sorted(p.stem for p in self.directory.glob("*.json"))

    def delete(self, plan_id: str) -> bool:
        path = self._path(plan_id)
        if path.exists():
            path.unlink()
            return True
        return False


def build_store(settings) -> PlanStore | None:
    """按配置构建存储（失败时返回 None，执行继续但不落盘）。"""
    try:
        return PlanStore(settings.checkpoint_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("checkpoint 目录不可用，持久化已禁用: %s", exc)
        return None
