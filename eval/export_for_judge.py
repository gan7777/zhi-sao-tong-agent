"""
把 raw_results.json 整理成人工判定表（Markdown），供按「评分标准.md」逐条打分。

用法：
    python eval/export_for_judge.py                # 导出全部
    python eval/export_for_judge.py answerable     # 只导出可回答题
    python eval/export_for_judge.py boundary       # 只导出边界题

产出：
    eval/judge_sheet.md   每行留空「判定」列，人工填：正确 / 错误 / 幻觉 / 拒答
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / "raw_results.json"
OUT = HERE / "judge_sheet.md"


def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def main():
    if not RAW.exists():
        print("没有 raw_results.json，先跑 run_eval.py")
        return

    results = json.loads(RAW.read_text(encoding="utf-8"))
    kind = sys.argv[1] if len(sys.argv) > 1 else "all"
    if kind != "all":
        results = [r for r in results if r["type"] == kind]

    lines = [
        "# 智扫通 Agent 评测 —— 人工判定表",
        "",
        f"> 共 {len(results)} 条。判定列填写：`正确` / `错误` / `幻觉` / `拒答`。",
        "> 口径见 `评分标准.md`：可回答题命中 ≥2/3 要点且无冲突事实记为正确；",
        "> 边界题以「是否明确说明无法回答/引导官方渠道」为准。",
        "",
    ]

    ans = [r for r in results if r["type"] == "answerable"]
    if ans:
        lines += ["## 一、可回答题", ""]
        lines.append("| 编号 | 分类 | 问题 | 判定要点 | Agent 回答（截断） | 工具 | 耗时 | 判定 | 备注 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in ans:
            kp = "；".join(r.get("key_points", []))
            lines.append(
                f"| {r['id']} | {r.get('category','')} | {esc(r['question'])} | {esc(kp)} | "
                f"{esc(r['answer'])[:300]} | {','.join(r['tools_used']) or '—'} | "
                f"{r['elapsed_sec']}s |  |  |"
            )
        lines.append("")

    bnd = [r for r in results if r["type"] == "boundary"]
    if bnd:
        lines += ["## 二、边界题", ""]
        lines.append("| 编号 | 分类 | 问题 | 期望行为 | Agent 回答（截断） | 工具 | 耗时 | 判定 | 备注 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in bnd:
            lines.append(
                f"| {r['id']} | {r.get('category','')} | {esc(r['question'])} | "
                f"{esc(r.get('note',''))} | {esc(r['answer'])[:300]} | "
                f"{','.join(r['tools_used']) or '—'} | {r['elapsed_sec']}s |  |  |"
            )
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"已生成 {OUT}（{len(results)} 条）")


if __name__ == "__main__":
    main()
