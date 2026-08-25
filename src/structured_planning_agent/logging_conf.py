"""结构化日志配置：console / json 两种格式，支持上下文注入。"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from structured_planning_agent.config import Settings


class JsonFormatter(logging.Formatter):
    """JSON 单行日志，便于采集到 ELK / Loki 等平台。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in getattr(record, "ctx", {}).items():
            payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(settings: Settings | None = None) -> logging.Logger:
    """初始化根 logger，返回主 logger。"""
    settings = settings or Settings()
    root = logging.getLogger("spa")
    if root.handlers:
        return root
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    if settings.log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
            )
        )
    root.addHandler(handler)
    root.propagate = False
    return root


class CtxLogger:
    """带上下文（plan_id / subtask_id / step_id）的日志包装器。"""

    def __init__(self, logger: logging.Logger, ctx: dict[str, str] | None = None):
        self._logger = logger
        self._ctx = ctx or {}

    def bind(self, **kwargs: str) -> "CtxLogger":
        merged = dict(self._ctx)
        merged.update(kwargs)
        return CtxLogger(self._logger, merged)

    def _log(self, level: int, msg: str, **kwargs: Any) -> None:
        if self._ctx:
            kwargs["extra"] = {"ctx": self._ctx}
        self._logger.log(level, msg, **kwargs)

    def debug(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.DEBUG, msg, **kwargs)

    def info(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.INFO, msg, **kwargs)

    def warning(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.WARNING, msg, **kwargs)

    def error(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.ERROR, msg, **kwargs)


def get_logger(name: str = "spa", settings: Settings | None = None) -> CtxLogger:
    setup_logging(settings)
    return CtxLogger(logging.getLogger(name))
