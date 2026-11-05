"""检索层评测：纯向量 vs 混合检索（BM25 + RRF），不调用大模型、不烧 token。

为什么单独做一层检索评测：
    端到端评测（run_eval.py）一条要跑 Agent 全流程，8~9 秒，还要花模型调用费；
    而"召回有没有把答案捞上来"是纯检索问题。先把这一层量出来，才知道
    端到端分数的变化到底是检索变好了，还是模型那一步运气好。

指标（对 41 条可回答题）：
    关键词命中率 - key_points 对应的 keywords 有多少出现在召回片段里
    全命中率     - 所有关键词都在召回片段里的题占比
    来源命中率   - 召回的片段里至少有一条来自标注的源文件
    多跳全命中   - 需要 2 个以上关键词的题里，全部命中的占比（这次优化的主战场）

用法：
    python eval/eval_retrieval.py            # 两种模式都跑并对比
    python eval/eval_retrieval.py --detail   # 额外打印每条的差异
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rag.vector_store import VectorStoreService  # noqa: E402

SET_PATH = Path(__file__).parent / "eval_set.json"
OUT_PATH = Path(__file__).parent / "retrieval_compare.json"


def hit_stats(docs, case):
    text = "".join(d.page_content for d in docs)
    sources = {str(d.metadata.get("source", "")) for d in docs}
    kws = case.get("keywords") or []
    hits = [kw for kw in kws if kw and kw in text]
    return {
        "kw_recall": len(hits) / len(kws) if kws else 0.0,
        "kw_full": bool(kws) and len(hits) == len(kws),
        "src_hit": any(case.get("source", "") in s for s in sources),
        "missed": [kw for kw in kws if kw and kw not in text],
    }


def evaluate(retriever, cases, tag, detail=False):
    rows = []
    for case in cases:
        docs = retriever.invoke(case["question"])
        st = hit_stats(docs, case)
        rows.append({
            "id": case["id"],
            "question": case["question"],
            "n_kw": len(case.get("keywords") or []),
            "missed": st["missed"],
            "kw_recall": round(st["kw_recall"], 3),
            "kw_full": st["kw_full"],
            "src_hit": st["src_hit"],
            "top_sources": [d.metadata.get("source", "") for d in docs],
        })
        if detail:
            flag = "OK " if st["kw_full"] else "MISS"
            print(f"  [{tag}] {flag} {case['id']} recall={st['kw_recall']:.2f} 缺={st['missed']}")

    n = len(rows) or 1
    multi = [r for r in rows if r["n_kw"] >= 2]
    summary = {
        "tag": tag,
        "n": len(rows),
        "avg_kw_recall": round(sum(r["kw_recall"] for r in rows) / n, 3),
        "kw_full_rate": round(sum(1 for r in rows if r["kw_full"]) / n, 3),
        "src_hit_rate": round(sum(1 for r in rows if r["src_hit"]) / n, 3),
        "multi_hop_n": len(multi),
        "multi_hop_full_rate": round(
            sum(1 for r in multi if r["kw_full"]) / len(multi), 3
        ) if multi else 0.0,
    }
    return summary, rows


def main():
    detail = "--detail" in sys.argv
    cases = [c for c in json.loads(SET_PATH.read_text(encoding="utf-8"))
             if c["type"] == "answerable"]
    print(f"可回答题 {len(cases)} 条，开始对比（不调用大模型）", flush=True)

    vs = VectorStoreService()
    try:
        print(f"向量库 chunk 数：{vs.vector_store._collection.count()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"读取 chunk 数失败：{e}", flush=True)

    results = {}
    for tag, retriever in (
        ("vector", vs.get_vector_retriever()),
        ("hybrid", vs.get_hybrid_retriever()),
    ):
        print(f"\n===== {tag} =====", flush=True)
        summary, rows = evaluate(retriever, cases, tag, detail)
        results[tag] = {"summary": summary, "rows": rows}
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {OUT_PATH}", flush=True)

    v, h = results["vector"]["summary"], results["hybrid"]["summary"]
    print("\n===== 对比 =====")
    for key, label in (
        ("avg_kw_recall", "关键词命中率"),
        ("kw_full_rate", "全命中率"),
        ("src_hit_rate", "来源命中率"),
        ("multi_hop_full_rate", "多跳全命中率"),
    ):
        delta = h[key] - v[key]
        arrow = "+" if delta >= 0 else ""
        print(f"{label:8s} 向量 {v[key]:.3f} -> 混合 {h[key]:.3f}   ({arrow}{delta:.3f})")


if __name__ == "__main__":
    main()
