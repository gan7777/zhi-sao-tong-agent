"""多 Agent 版评测脚本（与 run_eval.py 同一套 70 条题目，结果可直接对比）。

用法：
    python eval/run_eval_multi.py                 # 全量 70 条
    python eval/run_eval_multi.py 20 --fresh      # 前 20 条探成本
    python eval/run_eval_multi.py --only KB-08,KB-18 --out multi_subset.json

产出：
    eval/raw_results_multi.json  每条含 answer / tools_used / route / router_calls / 耗时

与单 Agent 版 eval/run_eval.py 的差异只有一处：调用 MultiAgent.invoke(query)，
评分口径、题目、重试策略、限速、逐条落盘全部保持一致，保证对比公平。
多出来的 router_calls 是 Supervisor 的路由决策次数，用来量化多 Agent 的额外成本。
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.supervisor_graph import MultiAgent  # noqa: E402
from eval.run_eval import check_vector_store  # noqa: E402  复用向量库自检，避免逻辑漂移
from util.logger_handler import logger  # noqa: E402

SET_PATH = Path(__file__).parent / "eval_set.json"
OUT_PATH = Path(__file__).parent / "raw_results_multi.json"
MAX_RETRY = 2
SLEEP_BETWEEN = 1.0


def load_done():
    if not OUT_PATH.exists():
        return set(), []
    try:
        old = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return set(), []
    return {r["id"] for r in old if not r.get("error")}, old


def run_one(agent, case):
    last_err = ""
    for attempt in range(MAX_RETRY + 1):
        try:
            out = agent.invoke(case["question"], thread_id="eval-" + case["id"])
            answer = out.get("answer") or ""
            if not isinstance(answer, str):
                answer = " ".join(str(x) for x in answer)
            return (
                answer,
                out.get("tools_used", []),
                out.get("route", ""),
                out.get("router_calls", 0),
                out.get("subagent_calls", 0),
                "",
            )
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            if attempt < MAX_RETRY:
                wait = 5 * (attempt + 1)
                logger.warning(f"[multi评测] {case['id']} 第 {attempt + 1} 次失败，{wait}s 后重试：{last_err[:120]}")
                time.sleep(wait)
    return "", [], "", 0, 0, last_err


def main():
    global OUT_PATH
    cases = json.loads(SET_PATH.read_text(encoding="utf-8"))

    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        cases = cases[: int(sys.argv[1])]

    if "--only" in sys.argv:
        ids = [i.strip() for i in sys.argv[sys.argv.index("--only") + 1].split(",") if i.strip()]
        cases = [c for c in cases if c["id"] in ids]
        print(f"--only 命中 {len(cases)} 条：{[c['id'] for c in cases]}", flush=True)

    if "--out" in sys.argv:
        OUT_PATH = Path(sys.argv[sys.argv.index("--out") + 1])
        if not OUT_PATH.is_absolute():
            OUT_PATH = Path(__file__).parent / OUT_PATH

    fresh = "--fresh" in sys.argv
    done_ids, old_results = (set(), []) if fresh else load_done()
    todo = [c for c in cases if c["id"] not in done_ids]

    print(f"用例总数 {len(cases)}，已完成 {len(done_ids)}，本次待跑 {len(todo)}", flush=True)
    if not todo:
        report(old_results)
        return

    check_vector_store(rebuild="--rebuild" in sys.argv)
    agent = MultiAgent()

    results = list(old_results)
    for i, case in enumerate(todo, 1):
        t0 = time.time()
        answer, tools, route, router_calls, subagent_calls, err = run_one(agent, case)
        rec = {
            **case,
            "answer": answer,
            "tools_used": tools,
            "tool_call_count": len(tools),
            "route": route,
            "router_calls": router_calls,
            "subagent_calls": subagent_calls,
            "elapsed_sec": round(time.time() - t0, 1),
            "error": err,
        }
        results = [r for r in results if r["id"] != case["id"]]
        results.append(rec)
        OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{i}/{len(todo)}] {case['id']} | route={route} | tools={tools} | "
              f"{rec['elapsed_sec']}s" + (f" | ERR {err[:80]}" if err else ""), flush=True)
        time.sleep(SLEEP_BETWEEN)

    print(f"\n完成，结果已写入 {OUT_PATH}", flush=True)
    report(results)


def report(results):
    if not results:
        return
    n = len(results)
    print(f"总条数 {n} | 平均耗时 {sum(r['elapsed_sec'] for r in results) / n:.1f}s")
    print(f"平均工具调用 {sum(r['tool_call_count'] for r in results) / n:.2f} | "
          f"零工具调用 {sum(1 for r in results if r['tool_call_count'] == 0)}")
    print(f"平均路由调用 {sum(r.get('router_calls', 0) for r in results) / n:.2f}")
    routes = {}
    for r in results:
        routes[r.get("route", "?")] = routes.get(r.get("route", "?"), 0) + 1
    print(f"路由分布 {routes}")
    print(f"异常 {sum(1 for r in results if r.get('error'))} 条")


if __name__ == "__main__":
    main()
