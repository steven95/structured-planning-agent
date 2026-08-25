"""工具抽象与内置工具实现。

生产可落地要点：
- 全部工具异步执行、返回结构化 ToolResult
- 文件类工具强制 workspace 根约束（防路径穿越）
- shell 工具默认关闭，由配置显式开启
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ToolResult:
    """工具执行结果。"""

    success: bool
    output: str = ""
    error: str | None = None
    duration_ms: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.success


class Tool(ABC):
    """工具基类。"""

    name: str = "base"
    description: str = ""
    #: 参数 JSON schema（供 LLM 约束与校验）
    parameters_schema: dict[str, object] = {}

    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        """执行工具。"""

    async def __call__(self, **kwargs) -> ToolResult:
        started = time.perf_counter()
        try:
            result = await self.execute(**kwargs)
        except Exception as exc:  # noqa: BLE001
            result = ToolResult(
                success=False, error=f"{type(exc).__name__}: {exc}"
            )
        result.duration_ms = round((time.perf_counter() - started) * 1000, 2)
        return result


# ============================================================
# 内置工具
# ============================================================

def _safe_path(workspace: Path, user_path: str) -> Path:
    """将用户路径约束在 workspace 内，防穿越。"""
    p = (workspace / user_path).resolve()
    root = workspace.resolve()
    if not (p == root or root in p.parents):
        raise PermissionError(f"路径 {user_path} 超出工作区 {root}")
    return p


class EchoTool(Tool):
    """调试用：回显输入。"""

    name = "echo"
    description = "回显传入的文本，用于链路调试"
    parameters_schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
    }

    async def execute(self, text: str = "") -> ToolResult:
        return ToolResult(success=True, output=text)


class FileReadTool(Tool):
    """读取工作区内文本文件。"""

    name = "file_read"
    description = "读取文本文件内容（限工作区内）"
    parameters_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, path: str = "") -> ToolResult:
        p = _safe_path(self.workspace, path)
        if not p.exists():
            return ToolResult(success=False, error=f"文件不存在: {p}")
        if p.is_dir():
            names = "\n".join(sorted(x.name for x in p.iterdir()))
            return ToolResult(success=True, output=f"[目录] {p}\n{names}")
        content = p.read_text(encoding="utf-8", errors="replace")
        return ToolResult(success=True, output=content)


class FileWriteTool(Tool):
    """写入文本文件（限工作区内，自动建目录）。"""

    name = "file_write"
    description = "创建或覆盖写入文本文件（限工作区内）"
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    }

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, path: str = "", content: str = "") -> ToolResult:
        p = _safe_path(self.workspace, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return ToolResult(success=True, output=f"已写入 {p} ({len(content)} 字符)")


class FileEditTool(Tool):
    """文件内字符串替换（限工作区内）。"""

    name = "file_edit"
    description = "在文件内执行字符串替换（old_str → new_str）"
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_str": {"type": "string"},
            "new_str": {"type": "string"},
        },
        "required": ["path", "old_str", "new_str"],
    }

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(
        self, path: str = "", old_str: str = "", new_str: str = ""
    ) -> ToolResult:
        p = _safe_path(self.workspace, path)
        if not p.exists():
            return ToolResult(success=False, error=f"文件不存在: {p}")
        text = p.read_text(encoding="utf-8")
        if old_str not in text:
            return ToolResult(
                success=False, error=f"未找到待替换片段: {old_str!r}"
            )
        new_text = text.replace(old_str, new_str, 1)
        p.write_text(new_text, encoding="utf-8")
        return ToolResult(success=True, output=f"已更新 {p}")


class ShellTool(Tool):
    """Shell 命令执行。默认关闭，由配置 SPA_ALLOW_SHELL 开启。"""

    name = "shell_command"
    description = "执行 shell 命令（需显式开启）"
    parameters_schema = {
        "type": "object",
        "properties": {
            "cmd": {"type": "string"},
            "timeout": {"type": "number"},
        },
        "required": ["cmd"],
    }

    def __init__(self, workspace: Path, allowed: bool = False, timeout: float = 30.0) -> None:
        self.workspace = workspace
        self.allowed = allowed
        self.default_timeout = timeout

    async def execute(self, cmd: str = "", timeout: float | None = None) -> ToolResult:
        if not self.allowed:
            return ToolResult(
                success=False,
                error="shell_command 未启用（配置 SPA_ALLOW_SHELL=true 开启）",
            )
        if not cmd:
            return ToolResult(success=False, error="cmd 为空")
        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=str(self.workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout or self.default_timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return ToolResult(
                    success=False, error=f"命令超时(>{timeout or self.default_timeout}s)"
                )
            out = stdout.decode(errors="replace")
            err = stderr.decode(errors="replace")
            success = proc.returncode == 0
            return ToolResult(
                success=success,
                output=out.strip(),
                error=err.strip() if not success else None,
                metadata={"returncode": proc.returncode},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(success=False, error=f"{type(exc).__name__}: {exc}")


class WebSearchTool(Tool):
    """网页搜索工具。预留接口，接外部搜索服务后启用。"""

    name = "web_search"
    description = "网页搜索（需配置搜索后端，当前为占位实现）"
    parameters_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}},
        "required": ["query"],
    }

    def __init__(self, backend: object | None = None) -> None:
        self.backend = backend

    async def execute(self, query: str = "", max_results: int = 5) -> ToolResult:
        if self.backend is None:
            return ToolResult(
                success=False,
                error="web_search 未接入后端（可注入 search backend 启用）",
            )
        results = await self.backend.search(query, max_results=max_results)
        return ToolResult(success=True, output=str(results))
