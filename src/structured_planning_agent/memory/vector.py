"""轻量本地向量化：零外部依赖的文本嵌入与余弦相似度检索。

设计取舍：
- 不依赖外部 embedding API / 预训练模型，保证「无 API Key 也能跑通」的项目基调
- 采用 hashing trick：字符级 n-gram 特征 + 符号哈希投影到固定维度向量
- 语义检索效果弱于模型 embedding，但对「任务描述相近」的轨迹召回足够实用
"""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_DIM = 512
_TOKEN_PAT = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """中文字符单独成 token，英文/数字按词，并补充字符级 bigram。"""
    text = (text or "").lower()
    chars: list[str] = []
    for part in _TOKEN_PAT.findall(text):
        if re.fullmatch(r"[\u4e00-\u9fff]", part):
            chars.append(part)
        else:
            chars.append(part)
    tokens = list(chars)
    # 中文 bigram：捕获"搭建项目"这类语义组合
    if len(tokens) >= 2:
        tokens += [
            tokens[i] + tokens[i + 1]
            for i in range(len(tokens) - 1)
            if re.fullmatch(r"[\u4e00-\u9fff]", tokens[i])
        ]
    return tokens


def _hash_feature(token: str, dim: int) -> int:
    """稳定字符串哈希（FNV-1a 变体），返回 [0, dim)。"""
    h = 2166136261
    for ch in token:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h % dim


def embed_text(text: str, dim: int = _DIM) -> list[float]:
    """文本 → 稠密向量（稀疏布尔特征聚合，未做 TF 加权，保持简单稳定）。"""
    vec = [0.0] * dim
    for token in tokenize(text):
        vec[_hash_feature(token, dim)] += 1.0
    return vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("向量维度不一致")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


@dataclass
class VectorRecord:
    """向量存储中的一条记录。"""

    doc_id: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """内存 + JSON 文件持久化的向量检索存储。"""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else None
        self._records: list[VectorRecord] = []
        if self._path is not None and self._path.exists():
            self._load()

    @property
    def path(self) -> Path | None:
        return self._path

    def __len__(self) -> int:
        return len(self._records)

    def add(self, vector: list[float], metadata: dict[str, Any]) -> str:
        doc_id = metadata.get("doc_id") or f"doc_{uuid.uuid4().hex[:12]}"
        self._records.append(VectorRecord(doc_id=doc_id, vector=vector, metadata=metadata))
        if self._path is not None:
            self._save()
        return doc_id

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        *,
        filter_meta: dict[str, Any] | None = None,
    ) -> list[VectorRecord]:
        """按余弦相似度返回 top-k，可选按元数据键值过滤。"""
        scored: list[tuple[float, VectorRecord]] = []
        for rec in self._records:
            if filter_meta:
                if not all(rec.metadata.get(k) == v for k, v in filter_meta.items()):
                    continue
            scored.append((cosine_similarity(vector, rec.vector), rec))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [rec for _, rec in scored[:top_k]]

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {
                "doc_id": r.doc_id,
                "vector": r.vector,
                "metadata": r.metadata,
            }
            for r in self._records
        ]
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for item in data:
            self._records.append(
                VectorRecord(
                    doc_id=item.get("doc_id", ""),
                    vector=[float(v) for v in item.get("vector", [])],
                    metadata=item.get("metadata", {}),
                )
            )
