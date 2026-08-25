"""事件模型：执行过程中的结构化事件，供外部订阅（可观测性 / 回调钩子）。"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EventKind(str, Enum):
    """事件类型。"""

    PLAN_CREATED = "plan_created"
    PLAN_COMPLETED = "plan_completed"
    PLAN_FAILED = "plan_failed"
    PLAN_STARTED = "plan_started"

    SUBTASK_STARTED = "subtask_started"
    SUBTASK_COMPLETED = "subtask_completed"
    SUBTASK_FAILED = "subtask_failed"

    STEP_STARTED = "step_started"
    STEP_SUCCEEDED = "step_succeeded"
    STEP_FAILED = "step_failed"
    STEP_RETRYING = "step_retrying"

    REPLAN_SUBTASK = "replan_subtask"
    REPLAN_GLOBAL = "replan_global"

    CHECKPOINT_SAVED = "checkpoint_saved"


class Event(BaseModel):
    """不可变事件对象。"""

    kind: EventKind
    plan_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
