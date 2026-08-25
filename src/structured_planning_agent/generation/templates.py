"""模板库：预置 + 业务沉淀的结构化任务模板。

模板是结构化数据，可直接实例化为可执行计划（零 LLM），
LLM 仅在需要细节增强时介入 —— 保持"符号系统主导"理念。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from structured_planning_agent.models.enums import FailureStrategy, TaskType


@dataclass
class StepTemplate:
    """步骤模板。"""

    name: str
    action: str
    args: dict[str, Any] = field(default_factory=dict)
    # 可选：参数工厂，接收 root_task，用于动态填充
    args_factory: Optional[Callable[[str], dict[str, Any]]] = None
    timeout: Optional[float] = None


@dataclass
class SubTaskTemplate:
    """子任务模板。"""

    name: str
    goal: str
    allowed_tools: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    # depends_on: 依赖的子任务 name
    failure_strategy: FailureStrategy = FailureStrategy.REPLAN_SUBTASK
    max_retries: int = 2
    steps: list[StepTemplate] = field(default_factory=list)


@dataclass
class TaskTemplate:
    """任务类型模板。"""

    task_type: TaskType
    description: str
    subtasks: list[SubTaskTemplate] = field(default_factory=list)

    def subtask_by_name(self, name: str) -> SubTaskTemplate | None:
        return next((s for s in self.subtasks if s.name == name), None)


class TemplateRegistry:
    """模板注册表：支持注册/覆盖/查询，便于业务沉淀。"""

    def __init__(self) -> None:
        self._templates: dict[TaskType, TaskTemplate] = {}

    def register(self, template: TaskTemplate) -> None:
        self._templates[template.task_type] = template

    def get(self, task_type: TaskType) -> TaskTemplate | None:
        return self._templates.get(task_type)

    def all(self) -> dict[TaskType, TaskTemplate]:
        return dict(self._templates)


def build_default_registry() -> TemplateRegistry:
    """内置模板库。CODING / RESEARCH 带完整步骤，其余为基础骨架。"""
    registry = TemplateRegistry()

    registry.register(
        TaskTemplate(
            task_type=TaskType.CODING,
            description="软件编码类任务",
            subtasks=[
                SubTaskTemplate(
                    name="环境与项目结构调研",
                    goal="摸清项目目录结构、运行时与依赖约束",
                    allowed_tools=["file_read", "shell_command"],
                    acceptance_criteria=[
                        "获取项目目录结构",
                        "确认语言版本与依赖清单",
                        "定位源码目录位置",
                    ],
                    steps=[
                        StepTemplate(
                            name="查看当前目录结构",
                            action="shell_command",
                            args={"cmd": "ls -la"},
                        ),
                        StepTemplate(
                            name="读取依赖配置文件",
                            action="file_read",
                            args={"path": "requirements.txt"},
                        ),
                    ],
                ),
                SubTaskTemplate(
                    name="核心功能代码实现",
                    goal="实现目标功能模块，满足验收标准",
                    allowed_tools=["file_write", "file_edit", "file_read"],
                    acceptance_criteria=[
                        "核心模块代码落地",
                        "覆盖正常与异常输入路径",
                        "无语法错误，可被 import",
                    ],
                    depends_on=["环境与项目结构调研"],
                    steps=[
                        StepTemplate(
                            name="创建核心模块文件",
                            action="file_write",
                            args_factory=lambda root_task: {
                                "path": "impl.py",
                                "content": f"# {root_task}\n",
                            },
                        ),
                        StepTemplate(
                            name="完善实现与异常处理",
                            action="file_edit",
                            args={"path": "impl.py"},
                        ),
                    ],
                ),
                SubTaskTemplate(
                    name="单元测试编写与验证",
                    goal="编写测试并验证实现正确性",
                    allowed_tools=["file_write", "shell_command", "file_read"],
                    acceptance_criteria=[
                        "测试文件落地",
                        "覆盖正常与异常场景",
                        "测试执行全部通过",
                    ],
                    depends_on=["核心功能代码实现"],
                    steps=[
                        StepTemplate(
                            name="编写单元测试用例",
                            action="file_write",
                            args={"path": "test_impl.py", "content": ""},
                        ),
                        StepTemplate(
                            name="运行测试验证",
                            action="shell_command",
                            args={"cmd": "pytest test_impl.py -v"},
                        ),
                    ],
                ),
            ],
        )
    )

    registry.register(
        TaskTemplate(
            task_type=TaskType.RESEARCH,
            description="调研分析类任务",
            subtasks=[
                SubTaskTemplate(
                    name="信息源检索与筛选",
                    goal="收集并筛选高质量信息源",
                    allowed_tools=["web_search", "file_read"],
                    acceptance_criteria=["信息源覆盖主要维度", "来源可靠可追溯"],
                ),
                SubTaskTemplate(
                    name="核心信息提取与整理",
                    goal="从素材中提取关键事实并结构化",
                    allowed_tools=["file_write", "file_read"],
                    acceptance_criteria=["关键事实已提取", "冲突信息已标注"],
                    depends_on=["信息源检索与筛选"],
                ),
                SubTaskTemplate(
                    name="结论汇总与报告生成",
                    goal="产出结构化研究报告",
                    allowed_tools=["file_write"],
                    acceptance_criteria=["报告结构完整", "结论有依据支撑"],
                    depends_on=["核心信息提取与整理"],
                ),
            ],
        )
    )

    registry.register(
        TaskTemplate(
            task_type=TaskType.DEPLOY,
            description="部署发布类任务",
            subtasks=[
                SubTaskTemplate(
                    name="构建产物",
                    goal="产出可部署构建物",
                    allowed_tools=["shell_command", "file_read"],
                    acceptance_criteria=["构建成功无报错", "产物路径明确"],
                ),
                SubTaskTemplate(
                    name="部署执行",
                    goal="将产物部署到目标环境",
                    allowed_tools=["shell_command"],
                    acceptance_criteria=["部署完成", "服务健康检查通过"],
                    depends_on=["构建产物"],
                ),
                SubTaskTemplate(
                    name="验证与回滚预案",
                    goal="验证部署结果并准备回滚",
                    allowed_tools=["shell_command", "file_read"],
                    acceptance_criteria=["验证用例通过", "回滚脚本就绪"],
                    depends_on=["部署执行"],
                ),
            ],
        )
    )

    registry.register(
        TaskTemplate(
            task_type=TaskType.DOCUMENT,
            description="文档写作类任务",
            subtasks=[
                SubTaskTemplate(
                    name="资料收集与大纲",
                    goal="收集素材并确定文档大纲",
                    allowed_tools=["file_read", "web_search"],
                    acceptance_criteria=["大纲覆盖全部要点"],
                ),
                SubTaskTemplate(
                    name="正文撰写",
                    goal="按大纲完成正文",
                    allowed_tools=["file_write"],
                    acceptance_criteria=["正文完整", "逻辑连贯"],
                    depends_on=["资料收集与大纲"],
                ),
                SubTaskTemplate(
                    name="校对与定稿",
                    goal="校对错漏并输出终稿",
                    allowed_tools=["file_read", "file_write"],
                    acceptance_criteria=["无错别字", "格式统一"],
                    depends_on=["正文撰写"],
                ),
            ],
        )
    )

    registry.register(
        TaskTemplate(
            task_type=TaskType.GENERIC,
            description="通用任务兜底模板",
            subtasks=[
                SubTaskTemplate(
                    name="任务分析与规划",
                    goal="拆解根任务为可执行动作",
                    allowed_tools=["file_read", "web_search"],
                    acceptance_criteria=["动作清单完整"],
                ),
                SubTaskTemplate(
                    name="执行与验证",
                    goal="按动作清单执行并验证结果",
                    allowed_tools=["file_write", "file_edit", "shell_command"],
                    acceptance_criteria=["动作全部执行", "结果可验证"],
                    depends_on=["任务分析与规划"],
                ),
            ],
        )
    )

    return registry
