"""多 Agent 协作：角色化 Agent + 编排器。

设计目标：在既有 PlanningEngine（单 Agent 闭环）之上提供一层轻量协作层。
- 每个 Agent 都是独立的"规划-执行"闭环角色
- Orchestrator 支持管线（planner→executor→reviewer）与分工（fan-out）两种模式
- 全程不引入外部 Agent 框架，保持零依赖基调
"""

from structured_planning_agent.agents.agent import (
    AgentResult,
    AgentStatus,
    BaseAgent,
    ExecutorAgent,
    PlannerAgent,
    ReviewerAgent,
)
from structured_planning_agent.agents.orchestrator import (
    CollaborationMode,
    Orchestrator,
    OrchestratorReport,
)

__all__ = [
    "AgentResult",
    "AgentStatus",
    "BaseAgent",
    "ExecutorAgent",
    "PlannerAgent",
    "ReviewerAgent",
    "CollaborationMode",
    "Orchestrator",
    "OrchestratorReport",
]
