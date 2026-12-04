"""路由评测：补 70 条主评测集的盲区。

为什么要单独做：
    主评测集 70 条全部是产品知识问答（50 可回答 + 20 边界），
    只能验证 KB 分支有没有退化，根本触发不到 report / utility / general 三个分支。
    没有这组数据，说"多 Agent 拆分有效"就是空口无凭。

评测内容：12 条覆盖四个分支的问法，测 Supervisor 路由准确率 + 分支是否真的执行。
产出：eval/routing_results.json
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.supervisor_graph import MultiAgent  # noqa: E402

SET = Path(__file__).parent / "routing_eval_set.json"
OUT = Path(__file__).parent / "routing_results.json"


def main():
    cases = json.loads(SET.read_text(encoding="utf-8"))
    agent = MultiAgent()
    results = []
    for i, case in enumerate(cases, 1):
        t0 = time.time()
        out = agent.invoke(case["question"], thread_id="route-" + case["id"])
        hit = out.get("route") == case["expected_route"]
        rec = {
            **case,
            "actual_route": out.get("route"),
            "route_hit": hit,
            "tools_used": out.get("tools_used", []),
            "answer_head": (out.get("answer") or "")[:160].replace("\n", " "),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        results.append(rec)
        print(f"[{i}/{len(cases)}] {case['id']} expect={case['expected_route']} "
              f"actual={rec['actual_route']} {'OK' if hit else 'MISS'} "
              f"tools={rec['tools_used']}", flush=True)
        time.sleep(0.5)

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for r in results if r["route_hit"])
    print(f"\n路由准确率 {ok}/{len(results)} = {ok / len(results) * 100:.1f}%")
    by_route = {}
    for r in results:
        b = by_route.setdefault(r["expected_route"], [0, 0])
        b[1] += 1
        b[0] += 1 if r["route_hit"] else 0
    print("分分支：" + " | ".join(f"{k} {v[0]}/{v[1]}" for k, v in by_route.items()))
    print(f"明细已写入 {OUT}")


if __name__ == "__main__":
    main()
