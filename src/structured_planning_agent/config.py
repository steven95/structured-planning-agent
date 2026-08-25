"""运行配置：环境变量 / .env 驱动，生产环境不改代码只改配置。

优先级：环境变量 > .env 文件 > 默认值
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置。"""

    model_config = SettingsConfigDict(
        env_prefix="SPA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------- LLM ----------
    llm_provider: str = Field(default="mock", description="openai / mock")
    llm_api_key: str | None = Field(default=None)
    llm_base_url: str | None = Field(default=None, description="OpenAI 兼容端点")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_timeout: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)

    # ---------- 执行 ----------
    workspace_dir: str = Field(
        default=".", description="工具执行的工作根目录（文件类工具的路径约束根）"
    )
    default_step_timeout: float = Field(default=60.0, gt=0)
    max_global_replans: int = Field(default=2, ge=0)
    default_subtask_max_retries: int = Field(default=2, ge=0)

    # ---------- 存储 ----------
    checkpoint_dir: str = Field(
        default="./.spa_checkpoints", description="计划 checkpoint 持久化目录"
    )
    auto_checkpoint: bool = Field(default=True)

    # ---------- 记忆 ----------
    memory_dir: str | None = Field(
        default=None, description="向量记忆持久化目录；None 时仅内存不落盘"
    )
    memory_top_k: int = Field(default=5, ge=1, description="记忆语义检索默认返回条数")

    # ---------- 日志 ----------
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="console", description="console / json")

    # ---------- 安全 ----------
    allow_shell: bool = Field(default=False, description="是否允许 shell_command 工具")
    shell_timeout: float = Field(default=30.0, gt=0)

    # ---------- 运行时 ----------
    engine_name: str = Field(default="spa-engine")

    @property
    def workspace_path(self) -> Path:
        return Path(self.workspace_dir).expanduser().resolve()

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint_dir).expanduser().resolve()


@lru_cache
def get_settings() -> Settings:
    """进程内共享单例配置。"""
    return Settings()
