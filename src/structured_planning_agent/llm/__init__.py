"""LLM 客户端抽象：所有 LLM 交互走该协议，便于替换 provider 与 mock。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel


@dataclass
class ChatMessage:
    role: str  # system / user / assistant
    content: str


@dataclass
class LLMResponse:
    content: str
    parsed: dict[str, Any] | None = None
    raw: Any = None


class LLMClient(ABC):
    """LLM 客户端协议（统一同步接口）。

    设计说明：
    - 全库统一使用同步 complete / close，避免 asyncio 事件循环混用。
    - 引擎执行阶段在 runner 中通过 asyncio.to_thread 将同步调用投递到
      线程池，从而保持对异步执行流的兼容。
    - 生产实现需保证：幂等 / 可重试、结构化输出失败时降级文本解析、
      超时与错误归一化为 LLMError。
    """

    @abstractmethod
    def complete(
        self,
        messages: list[ChatMessage],
        *,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """完成一次对话（同步）。

        :param response_schema: 传入 Pydantic 模型时要求模型按该结构输出 JSON。
        """

    def close(self) -> None:  # pragma: no cover - 可选实现
        pass
