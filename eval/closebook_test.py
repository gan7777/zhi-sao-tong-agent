"""
闭卷对照实验（Closed-Book Baseline）

回答一个尖锐质疑：知识库文档（产品手册）可能已在大模型预训练语料里，
94.3% 到底是 RAG 检索的功劳，还是模型"背出来的"？

方法：
    同一份 70 条评测集，**不给任何检索上下文、不给任何工具**，让裸模型直接回答。
    再用与开卷（raw_results.json）完全相同的评分口径打分，两个分数一减，
    差值就是"检索带来的增益"，即 RAG 的真实贡献。

    - 若闭卷分远低于开卷分（预期如此）→ 检索贡献实锤，质疑正面化解
    - 若闭卷分接近开卷分 → 说明题目确实在模型记忆里，评测集必须换题/改写，
      这是诚实面对的结果，也是下一轮迭代的输入

实现说明：
    与开卷评测（run_eval.py 走项目内 langchain 链路）不同，本脚本直接走
    DashScope OpenAI 兼容接口裸调 qwen-max——**故意不引入项目任何模块**：
    闭卷实验的前提就是"排除一切项目组件"，连 RAG 包都不 import，
    这样闭卷/开卷的唯一变量只剩下"有无检索"，变量控制最干净。
    模型与开卷完全一致（qwen-max）。

用法：
    python eval/closebook_test.py      # 全量 70 条
    python eval/closebook_test.py 5    # 先跑 5 条探成本

成本参考：qwen-max 70 条纯问答（无检索、无工具），远低于开卷评测。
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SET_PATH = HERE / "eval_set.json"
OUT_PATH = HERE / "raw_results_closebook.json"

# DashScope OpenAI 兼容端点
API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
MODEL = "qwen-max"  # 与 config/rag.yml 的 chat_model_name 保持一致

MAX_RETRY = 2
SLEEP_BETWEEN = 1.0

# 关键：闭卷人设。明确说"没有知识库"，与开卷的 RAG 人设形成唯一变量差
CLOSEBOOK_SYSTEM = (
    "你是一个通用AI助手。你没有任何产品知识库、文档或检索工具，"
    "只能凭借你自己已有的知识回答。如果不确定，直接说不确定，不要编造。"
)


def call_llm(question: str) -> str:
    """直接 HTTP 裸调 qwen-max，不经过项目任何组件。"""
    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError("DASHSCOPE_API_KEY 未设置")

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": CLOSEBOOK_SYSTEM},
            {"role": "user", "content": question},
        ],
        "temperature": 0.1,  # 与开卷评测一致的低温设定，减少随机性干扰
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

    cases = json.loads(SET_PATH.read_text(encoding="utf-8"))
    if limit:
        cases = cases[:limit]

    # 断点续跑：已有结果按 id 跳过
    done = {}
    if OUT_PATH.exists():
        done = {r["id"]: r for r in json.loads(OUT_PATH.read_text(encoding="utf-8"))}

    results = list(done.values())

    for i, c in enumerate(cases):
        if c["id"] in done:
            continue

        answer, elapsed = None, None
        for attempt in range(MAX_RETRY + 1):
            try:
                t0 = time.time()
                answer = call_llm(c["question"])
                elapsed = round(time.time() - t0, 1)
                break
            except Exception as e:
                print(f"[{c['id']}] 第{attempt + 1}次失败: {e}")
                time.sleep(5 * (attempt + 1))

        rec = {
            "id": c["id"],
            "type": c["type"],
            "question": c["question"],
            "answer": answer if answer else "__FAILED__",
            "tools": [],          # 闭卷：没有任何工具调用，这是与开卷的本质区别
            "elapsed": elapsed,
        }
        results.append(rec)

        # 逐条落盘，进程被杀也不丢
        OUT_PATH.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[{i + 1}/{len(cases)}] {c['id']} {'ok' if answer else 'FAILED'}")

        time.sleep(SLEEP_BETWEEN)

    print(f"\n完成。共 {len(results)} 条 → {OUT_PATH}")
    print("下一步：python eval/score_compare.py raw_results_closebook.json raw_results.json")
    print("（闭卷分 vs 开卷分，差值 = RAG 检索的真实贡献）")


if __name__ == "__main__":
    main()
