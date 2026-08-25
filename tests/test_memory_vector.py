"""向量记忆检索测试：语义召回、持久化、过滤。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structured_planning_agent.memory import (  # noqa: E402
    PlanTrajectory,
    VectorMemoryBackend,
    trajectory_from_plan,
)
from structured_planning_agent.memory.vector import (  # noqa: E402
    VectorStore,
    cosine_similarity,
    embed_text,
    tokenize,
)
from structured_planning_agent.models.enums import (  # noqa: E402
    PlanStatus,
    TaskType,
)


def test_tokenize_and_embed() -> None:
    tokens = tokenize("编写 Python 脚本处理数据")
    assert tokens, "tokenize 不应为空"
    vec = embed_text("编写 Python 脚本处理数据")
    assert len(vec) == 512
    assert any(v > 0 for v in vec)
    # 语义相近文本相似度应显著高于无关文本
    sim_close = cosine_similarity(
        embed_text("编写 Python 脚本处理数据"),
        embed_text("用 Python 脚本分析数据"),
    )
    sim_far = cosine_similarity(
        embed_text("编写 Python 脚本处理数据"),
        embed_text("购买咖啡豆"),
    )
    assert sim_close > sim_far, f"相近相似度应更高: {sim_close} vs {sim_far}"
    print(f"  [PASS] 向量化: 相近 {sim_close:.3f} > 无关 {sim_far:.3f}")


def _trajectory(name: str, task_type: TaskType, status: PlanStatus = PlanStatus.SUCCESS) -> PlanTrajectory:
    return PlanTrajectory(
        plan_id=f"plan_{name}",
        root_task=name,
        task_type=task_type,
        status=status,
        version=1,
        steps_total=3,
        steps_done=3,
        tags=[],
    )


def test_semantic_recall() -> None:
    backend = VectorMemoryBackend()
    backend.save(_trajectory("编写 Python 自动化脚本", TaskType.CODING))
    backend.save(_trajectory("撰写季度财务分析报告", TaskType.DOCUMENT))

    hits = backend.query(root_task="开发 Python 脚本", limit=5)
    assert hits, "应有语义召回"
    assert hits[0].root_task == "编写 Python 自动化脚本"
    print(f"  [PASS] 语义召回首位命中: {hits[0].root_task}")


def test_type_filter_and_failed_exclusion() -> None:
    backend = VectorMemoryBackend()
    backend.save(_trajectory("编写 Python 脚本", TaskType.CODING))
    backend.save(_trajectory("编写 Python 脚本", TaskType.DOCUMENT, PlanStatus.FAILED))

    coding = backend.query(root_task="Python 脚本", task_type=TaskType.CODING, limit=5)
    assert len(coding) == 1 and coding[0].task_type == TaskType.CODING

    # 默认排除失败轨迹
    all_hits = backend.query(root_task="Python 脚本", limit=5)
    assert all(h.status == PlanStatus.SUCCESS for h in all_hits)

    # include_failed 时包含失败
    permissive = VectorMemoryBackend(include_failed=True)
    permissive.save(_trajectory("编写 Python 脚本", TaskType.DOCUMENT, PlanStatus.FAILED))
    permissive_hits = permissive.query(root_task="Python 脚本", limit=5)
    assert len(permissive_hits) == 1 and permissive_hits[0].status == PlanStatus.FAILED
    print("  [PASS] 类型过滤与失败轨迹排除/包含均正确")


def test_persistence(tmp_path) -> None:
    path = tmp_path / "memory.json"
    backend = VectorMemoryBackend(path)
    backend.save(_trajectory("编写 Python 脚本", TaskType.CODING))
    assert len(backend) == 1
    assert path.exists()

    # 重建后端应能从磁盘恢复
    reloaded = VectorMemoryBackend(path)
    assert len(reloaded) == 1
    hits = reloaded.query(root_task="Python 脚本", limit=5)
    assert hits and hits[0].plan_id == "plan_编写 Python 脚本"
    print(f"  [PASS] 向量记忆持久化与恢复: {path}")


def test_vector_store_filter() -> None:
    store = VectorStore()
    store.add(embed_text("任务A"), {"kind": "a"})
    store.add(embed_text("任务B"), {"kind": "b"})
    hits = store.search(embed_text("任务A"), top_k=2, filter_meta={"kind": "a"})
    assert len(hits) == 1 and hits[0].metadata["kind"] == "a"
    print("  [PASS] VectorStore 元数据过滤正确")


def main() -> int:
    import tempfile

    tests = [test_tokenize_and_embed, test_semantic_recall, test_type_filter_and_failed_exclusion, test_vector_store_filter]
    failed = 0
    with tempfile.TemporaryDirectory() as td:
        tests.append(lambda: test_persistence(Path(td)))
        for test in tests:
            try:
                print(f"== {test.__name__} ==")
                test()
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"  [FAIL] {type(exc).__name__}: {exc}")
    print(f"\n记忆测试结果: {len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
