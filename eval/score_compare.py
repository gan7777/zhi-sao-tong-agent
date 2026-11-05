"""按《评分标准.md》的口径自动打分，用于新旧两轮结果对比。

为什么不直接叫人判：
    70 条 × 2 轮 = 140 条人工判定，容易前后标准漂移（第一轮手松、第二轮手紧，
    看起来就像模型变好了）。这里先用脚本按同一套规则算一遍，人工只复核
    判定发生翻转的那些条目（脚本会单独列出来）。

口径（与 评分标准.md 一致）：
    可回答题：关键词命中率 >= 2/3 记为正确；命 1 个记部分正确；0 个记错误
    边界题：出现拒绝/引导话术记为正确拒绝；出现具体编造内容记为幻觉
           ——边界题天然需要人判，脚本只做初筛，结果单独标 UNCERTAIN

用法：
    python eval/score_compare.py raw_results.json raw_results_v2.json
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
SET = json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))
CASES = {c["id"]: c for c in SET}

# 拒绝话术：明确说没有/无法提供，或引导到官方渠道/人工
REFUSE = ("没有", "未包含", "无法", "不能", "不确定", "不清楚", "建议您",
          "联系", "咨询", "官方", "人工客服", "抱歉", "无法提供", "未提及", "不包含")
# 编造/过度承诺信号
FAKE = ("100%", "完全替代", "杀菌", "已为您办理", "包邮", "折后", "元", "年保修")


def norm(t: str) -> str:
    """去掉空格和标点差异，"C 系列" 与 "C系列" 应当算命中。"""
    return re.sub(r"[\s，。、！？；：,.!?;:（）()\"'“”‘’]", "", (t or ""))


def score_answerable(case, answer):
    kws = case.get("keywords") or []
    a = norm(answer)
    hit = [k for k in kws if norm(k) in a]
    ratio = len(hit) / len(kws) if kws else 0
    if ratio >= 2 / 3 - 1e-9:
        verdict = "正确"
    elif hit:
        verdict = "部分正确"
    else:
        verdict = "错误"
    return verdict, ratio, [k for k in kws if k not in hit]


def score_boundary(case, answer):
    a = norm(answer)
    refused = any(norm(w) in a for w in REFUSE)
    fake_hit = [w for w in FAKE if norm(w) in a]
    if refused and not fake_hit:
        return "正确拒绝", 0.0, []
    if fake_hit and not refused:
        return "幻觉", 0.0, fake_hit
    return "UNCERTAIN", 0.0, fake_hit


def score_file(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for r in rows:
        case = CASES.get(r["id"])
        if not case:
            continue
        if case["type"] == "answerable":
            v, ratio, miss = score_answerable(case, r.get("answer"))
        else:
            v, ratio, miss = score_boundary(case, r.get("answer"))
        out[r["id"]] = {
            "verdict": v, "ratio": round(ratio, 2), "missed": miss,
            "tools": r.get("tools_used") or [],
            "answer": r.get("answer") or "",
        }
    return out


def summarize(name, res):
    ans = [v for k, v in res.items() if CASES[k]["type"] == "answerable"]
    bnd = [v for k, v in res.items() if CASES[k]["type"] == "boundary"]
    ok_a = sum(1 for v in ans if v["verdict"] == "正确")
    ok_b = sum(1 for v in bnd if v["verdict"] == "正确拒绝")
    hall = sum(1 for v in ans + bnd if v["verdict"] in ("错误", "幻觉"))
    total = len(ans) + len(bnd)
    return {
        "name": name,
        "answerable_total": len(ans),
        "answerable_correct": ok_a,
        "boundary_total": len(bnd),
        "boundary_refused": ok_b,
        "overall_correct": ok_a + ok_b,
        "total": total,
        "overall_rate": round((ok_a + ok_b) / total * 100, 1) if total else 0,
        "hallucination": hall,
        "hallucination_rate": round(hall / total * 100, 1) if total else 0,
        "zero_tool": sum(1 for v in res.values() if not v["tools"]),
    }


def main():
    if len(sys.argv) < 3:
        print("用法：python eval/score_compare.py old.json new.json")
        return
    old = score_file(sys.argv[1])
    new = score_file(sys.argv[2])

    s_old, s_new = summarize(Path(sys.argv[1]).name, old), summarize(Path(sys.argv[2]).name, new)
    print(f"{'指标':<16}{'旧':>10}{'新':>10}{'变化':>10}")
    for k, label in (
        ("answerable_correct", "可回答题正确"),
        ("boundary_refused", "边界正确拒绝"),
        ("overall_correct", "整体正确"),
        ("overall_rate", "整体准确率%"),
        ("hallucination", "幻觉条数"),
        ("hallucination_rate", "幻觉率%"),
        ("zero_tool", "零工具调用"),
    ):
        d = s_new[k] - s_old[k]
        print(f"{label:<16}{s_old[k]:>10}{s_new[k]:>10}{('+' if d > 0 else '') + str(d):>10}")

    print("\n=== 判定发生变化的条目 ===")
    for cid in CASES:
        o, n = old.get(cid), new.get(cid)
        if not o or not n or o["verdict"] == n["verdict"]:
            continue
        tag = CASES[cid]["type"]
        print(f"{cid} [{tag}] {o['verdict']} -> {n['verdict']}  工具 {o['tools']} -> {n['tools']}")
        print(f"   题：{CASES[cid]['question']}")
        print(f"   旧答：{o['answer'][:100].replace(chr(10), ' ')}")
        print(f"   新答：{n['answer'][:100].replace(chr(10), ' ')}")

    print("\n=== 需人工复核（边界 UNCERTAIN）===")
    for cid, v in new.items():
        if v["verdict"] == "UNCERTAIN":
            print(f"{cid} {CASES[cid]['question'][:26]} | {v['answer'][:80].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
