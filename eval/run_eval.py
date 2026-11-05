"""
智扫通 Agent 评测脚本（只读评测，不改动任何业务代码）

用法：
    python eval/run_eval.py            # 跑全量 70 条
    python eval/run_eval.py 20         # 只跑前 20 条（先探成本用）
    python eval/run_eval.py 20 --fresh # 忽略已有结果，重跑前 20 条
    python eval/run_eval.py 20 --rebuild # md5 有记录但向量库为空时，强制重建知识库

特性：
    - 向量库自检：collection 为空时自动 load_document（MD5 去重，已入库文件不重复计费）
    - 断点续跑：已有结果按 id 跳过，中断后重跑不会重复烧钱
    - 失败重试：单次异常重试 2 次，退避 5s/15s
    - 限速：每条之间间隔 SLEEP_BETWEEN 秒，避免触发 RPM 限制
    - 逐条落盘：每跑完一条立即写文件，进程被杀也不丢已跑数据

产出：
    eval/raw_results.json  每条的题目、Agent 回答、调用过的工具、耗时
    判定由人工按 eval/评分标准.md 完成，不在这里自动打分
"""

import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.react_agent import ReactAgent  # noqa: E402
from rag.vector_store import VectorStoreService  # noqa: E402
from util.logger_handler import logger  # noqa: E402

SET_PATH = Path(__file__).parent / "eval_set.json"
OUT_PATH = Path(__file__).parent / "raw_results.json"

# 与提示词约定一致：单次会话工具调用上限 5 次，留足余量给模型思考步骤
RECURSION_LIMIT = 15
MAX_RETRY = 2
SLEEP_BETWEEN = 1.0


def check_vector_store(rebuild=False):
    """评测前自检：向量库里到底有没有数据。没数据的话 RAG 检索必然返回空，
    50 条可回答题的结果会全部失真，等于白跑。

    这里还要处理一个真实存在的坑：md5.text 只记录"这个文件入库过"，
    并不校验库里是否真的还在。一旦 chroma_db 被清空或重建，load_document()
    会因为 md5 命中而全部跳过，向量库永远补不回来。
    所以 count == 0 且 md5 有记录时，必须先清 md5 再入库。
    """
    vs = VectorStoreService()
    try:
        count = vs.vector_store._collection.count()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[评测自检] 无法读取 collection 数量：{e}")
        return
    md5_path = Path(ROOT) / "md5.text"
    md5_count = len(md5_path.read_text(encoding="utf-8").split()) if md5_path.exists() else 0
    logger.info(f"[评测自检] 向量库 {count} 条文档 / md5 记录 {md5_count} 条")

    if count > 0:
        return

    if md5_count > 0:
        logger.warning("[评测自检] 检测到状态不一致：md5 有记录但向量库为空，MD5 去重会导致全部跳过")
        if not rebuild:
            logger.warning("[评测自检] 如需强制重建，请加 --rebuild 参数")
            return
        backup = md5_path.with_suffix(".text.bak")
        backup.write_text(md5_path.read_text(encoding="utf-8"), encoding="utf-8")
        md5_path.write_text("", encoding="utf-8")
        logger.warning(f"[评测自检] 已备份 md5 记录到 {backup.name} 并清空，准备重新入库")

    logger.warning("[评测自检] 向量库为空，执行 load_document() 重新入库")
    vs.load_document()
    try:
        after = vs.vector_store._collection.count()
        logger.info(f"[评测自检] 入库后共 {after} 条文档")
        if after == 0:
            logger.error("[评测自检] 入库后仍为 0 条，请检查 embedding 额度与 data/ 目录")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[评测自检] 复核失败：{e}")


def extract_tool_calls(messages):
    tools = []
    for m in messages:
        calls = getattr(m, "tool_calls", None)
        if calls:
            for c in calls:
                name = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
                if name:
                    tools.append(name)
    return tools


def load_done():
    """已完成的用例 id 集合，用于断点续跑"""
    if not OUT_PATH.exists():
        return set(), []
    try:
        old = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return set(), []
    done = {r["id"] for r in old if not r.get("error")}
    return done, old


def run_one(agent, case):
    """跑单条，带重试。返回 (answer, tools, err)"""
    last_err = ""
    for attempt in range(MAX_RETRY + 1):
        try:
            out = agent.agent.invoke(
                {"messages": [{"role": "user", "content": case["question"]}]},
                context={"report": False},
                config={"recursion_limit": RECURSION_LIMIT},
            )
            messages = out.get("messages", []) if isinstance(out, dict) else []
            answer = messages[-1].content if messages else ""
            if not isinstance(answer, str):
                answer = " ".join(str(x) for x in answer)
            return answer, extract_tool_calls(messages), ""
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            if attempt < MAX_RETRY:
                wait = 5 * (attempt + 1)
                logger.warning(f"[评测] {case['id']} 第 {attempt + 1} 次失败，{wait}s 后重试：{last_err[:120]}")
                time.sleep(wait)
    return "", [], last_err


def main():
    global OUT_PATH
    cases = json.loads(SET_PATH.read_text(encoding="utf-8"))

    limit = None
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        limit = int(sys.argv[1])
        cases = cases[:limit]

    # --only KB-08,KB-18 ：只跑指定用例，用于改完检索/提示词后做小样本回归
    if "--only" in sys.argv:
        ids = sys.argv[sys.argv.index("--only") + 1].split(",")
        ids = [i.strip() for i in ids if i.strip()]
        cases = [c for c in cases if c["id"] in ids]
        print(f"--only 命中 {len(cases)} 条：{[c['id'] for c in cases]}", flush=True)

    # --out 指定结果文件，避免小样本回归覆盖 70 条基线
    if "--out" in sys.argv:
        OUT_PATH = Path(sys.argv[sys.argv.index("--out") + 1])
        if not OUT_PATH.is_absolute():
            OUT_PATH = Path(__file__).parent / OUT_PATH

    fresh = "--fresh" in sys.argv
    done_ids, old_results = (set(), []) if fresh else load_done()
    todo = [c for c in cases if c["id"] not in done_ids]

    print(f"用例总数 {len(cases)}，已完成 {len(done_ids)}，本次待跑 {len(todo)}", flush=True)
    if not todo:
        print("没有待跑用例，直接输出统计", flush=True)
        report(old_results)
        return

    check_vector_store(rebuild="--rebuild" in sys.argv)
    agent = ReactAgent()

    results = list(old_results)
    for i, case in enumerate(todo, 1):
        t0 = time.time()
        answer, tools, err = run_one(agent, case)
        rec = {
            **case,
            "answer": answer,
            "tools_used": tools,
            "tool_call_count": len(tools),
            "elapsed_sec": round(time.time() - t0, 1),
            "error": err,
        }
        # 只保留本次范围内的结果，避免与旧结果重复
        results = [r for r in results if r["id"] != case["id"]]
        results.append(rec)
        OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{i}/{len(todo)}] {case['id']} | tools={tools} | {rec['elapsed_sec']}s"
              + (f" | ERR {err[:80]}" if err else ""), flush=True)
        time.sleep(SLEEP_BETWEEN)

    print(f"\n完成，结果已写入 {OUT_PATH}", flush=True)
    report(results)


def report(results):
    if not results:
        return
    answerable = [r for r in results if r["type"] == "answerable"]
    boundary = [r for r in results if r["type"] == "boundary"]
    errs = [r for r in results if r.get("error")]
    print(f"可回答题 {len(answerable)} 条，边界题 {len(boundary)} 条，异常 {len(errs)} 条")
    print(f"平均耗时 {sum(r['elapsed_sec'] for r in results) / max(len(results), 1):.1f}s")
    print(f"平均工具调用次数 {sum(r['tool_call_count'] for r in results) / max(len(results), 1):.2f}")
    print(f"零工具调用条数 {sum(1 for r in results if r['tool_call_count'] == 0)}")


if __name__ == "__main__":
    main()
