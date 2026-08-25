"""OpenAI 兼容 LLM 客户端（基于 httpx 同步 Client）。

支持任意 OpenAI 兼容端点（OpenAI / Azure / vLLM / 各类网关）。
- 结构化输出：优先 json_schema / json_object，失败降级文本解析
- 超时、指数退避重试、错误归一化为 LLMError
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx
from pydantic import BaseModel

from structured_planning_agent.exceptions import LLMError
from structured_planning_agent.llm import ChatMessage, LLMClient, LLMResponse

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class OpenAIClient(LLMClient):
    """OpenAI 兼容聊天补全客户端（同步）。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise LLMError("OpenAIClient 需要 api_key，请配置 SPA_LLM_API_KEY")
        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries
        url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self._url = f"{url}/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.Client(timeout=timeout)

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [m.__dict__ for m in messages],
            "temperature": temperature,
        }
        if response_schema is not None:
            schema = response_schema.model_json_schema()
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "strict": True,
                    "schema": schema,
                },
            }
        else:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.post(
                    self._url, json=payload, headers=self._headers
                )
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = self._try_parse(content, response_schema)
                return LLMResponse(content=content, parsed=parsed, raw=data)
            except (httpx.HTTPStatusError, httpx.TimeoutException) as exc:
                last_err = exc
                if attempt < self._max_retries:
                    time.sleep(2**attempt)
                    continue
            except Exception as exc:  # noqa: BLE001 - 归一化
                last_err = exc
                break
        raise LLMError(f"LLM 调用失败: {last_err}")

    @staticmethod
    def _try_parse(
        content: str, schema: type[BaseModel] | None
    ) -> dict[str, Any] | None:
        text = content.strip()
        if not text:
            return None
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            m = _JSON_BLOCK_RE.search(text)
            if not m:
                return None
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                return None
        if schema is not None:
            try:
                obj = schema.model_validate(obj).model_dump()
            except Exception:  # noqa: BLE001
                return obj
        return obj

    def close(self) -> None:
        self._client.close()
