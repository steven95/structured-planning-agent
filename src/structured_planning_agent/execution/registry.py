"""工具注册表：统一管理工具注册 / 查询 / 白名单。"""

from __future__ import annotations

from pathlib import Path

from structured_planning_agent.config import Settings
from structured_planning_agent.exceptions import ToolNotFoundError
from structured_planning_agent.execution.tools import (
    EchoTool,
    FileEditTool,
    FileReadTool,
    FileWriteTool,
    ShellTool,
    Tool,
    WebSearchTool,
)


class ToolRegistry:
    """线程/事件循环安全的工具注册表。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFoundError(f"工具未注册: {name}")
        return tool

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def snapshot(self) -> dict[str, Tool]:
        return dict(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools


def build_default_registry(settings: Settings) -> ToolRegistry:
    """按配置构建默认工具集。"""
    workspace = settings.workspace_path
    registry = ToolRegistry()
    registry.register(EchoTool())
    registry.register(FileReadTool(workspace))
    registry.register(FileWriteTool(workspace))
    registry.register(FileEditTool(workspace))
    registry.register(
        ShellTool(
            workspace,
            allowed=settings.allow_shell,
            timeout=settings.shell_timeout,
        )
    )
    registry.register(WebSearchTool())
    return registry
