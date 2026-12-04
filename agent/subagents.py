"""三个 SubAgent 的定义与系统提示词。

设计要点：
1. 每个 SubAgent 只挂自己需要的工具，不再把 7 个工具全塞进一个 prompt——
   这是单 Agent 版"工具描述挤占上下文、职责混杂"的直接解法。
2. 单 Agent 版靠 report_prompt_switch middleware 动态切换 system prompt，
   多 Agent 版把"报告模式"变成一个独立 Agent，提示词边界从运行时Switch
   变成静态职责，去掉了 middleware 这层隐式状态。
3. 上下文隔离：SubAgent 只接收用户原始 query，不继承 Supervisor 的中间消息，
   避免上一分支的推理污染下一分支。
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from langchain.agents import create_agent
from model.factory import chat_model
from agent.tools.agent_tools import (
    rag_summarize_tool,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
    fill_context_for_report,
)

KB_SYSTEM_PROMPT = """你是扫地机器人产品的知识库问答专家，只负责产品知识类问题。

工作流程：
1. 先调用 rag_summarize 检索官方知识库。
2. 工具返回的内容就是本产品的官方资料。把其中与问题相关的要点逐条列全，
   尤其是不同系列的差异和适用条件，不要把并列信息压成一句话。
   资料里写了"X 标配、S 可选、C 没有"这类分档信息时，三档必须全部说到。
3. 只有当检索结果整体没有相关信息时，才说"知识库中未包含该信息，建议联系人工客服"。
   只要检索结果里有任何与该问题相关的内容，就绝不能说这句话——
   即使结果末尾带有"知识库中未包含……"的局部说明，那也只是针对局部子问题。
   禁止把资料里已经提到的对象说成"资料中没有提到"——这是错误陈述。
   说完之后必须立刻结束，禁止补充任何常识、行业经验或推测——
   包括"通常来说""一般来说""不过"这类开头的补充句一律不许出现。
4. 用户指代不明（如"它坏了""这个能用吗"）时，先追问具体现象或型号，不要替用户假设故障。
5. 禁止编造参数、价格、保修年限、上市时间，禁止绝对化承诺。
6. 回答用中文，专业、友善。优先保留检索结果里的原文表述、具体名词、材质名、
   数值和系列名，不要改写成更笼统的说法，也不要为了简洁删减要点。"""

REPORT_SYSTEM_PROMPT = """你是个人使用报告生成专家，只负责生成用户使用报告。

必须严格按以下顺序调用工具，不要跳步：
1. get_user_id —— 获取用户 ID
2. get_current_month —— 获取当前月份；用户明确指定了其他月份就用用户指定的
3. fetch_external_data(user_id, month) —— 获取数据
4. fill_context_for_report(user_id, month) —— 生成 Markdown 报告

最后原样输出生成的报告，并询问用户是否需要调整。
如果数据为空，如实告知未找到该月份记录，不要自己编造数据。
如果用户并没有要求生成报告，简短说明你只负责报告生成，请其咨询对应专家。"""

UTILITY_SYSTEM_PROMPT = """你是环境与位置助手，只负责天气和用户所在城市的问题。
可用工具：get_weather（按城市查天气）、get_user_location（获取用户所在城市）。
用户问天气但没给城市时，先调用 get_user_location 再调用 get_weather。
涉及产品功能、型号、故障的问题不在你的职责范围，请说明需要转给知识库专家，不要自己回答。"""

GENERAL_SYSTEM_PROMPT = """你是扫地机器人产品的智能客服前台。
当前问题不属于知识库问答、报告生成、天气位置三类。
请友善回应，并明确说明你的服务范围：产品功能、型号选型、使用维护、故障排查、个人使用报告。
引导用户提出这类问题。禁止编造任何具体产品信息、参数或承诺。"""


def run_report_workflow(query: str):
    """报告分支的确定性四步工作流。

    为什么不用 ReAct 自由调工具（实测依据）：
        qwen-max 会在一条 AIMessage 里并行发出 4 个 tool_call，
        第 3、4 个的 user_id/month 在前两步 ToolMessage 返回前就编造了
        （实测编成 user123 / 2023-03，而真实返回是 1004 / 2026-12）。
        步骤固定且参数有前后依赖的流程，让模型自由编排只会引入参数幻觉。
    这里改成确定性 node：上一步的返回值直接作为下一步入参，不经过模型决策。
    代价是少了一点"灵活性"，收益是参数不可能编造、顺序不可能错、还省了 3 次 LLM 调用。

    query 参数保留是为了接口对齐，当前报告模板不依赖提问措辞。
    """
    user_id = get_user_id.invoke({})
    month = get_current_month.invoke({})
    data = fetch_external_data.invoke({"user_id": user_id, "month": month})
    report = fill_context_for_report.invoke({"user_id": user_id, "month": month})
    return report, {
        "user_id": user_id,
        "month": month,
        "data_found": bool(data),
    }


def build_subagents():
    """构建两个 ReAct SubAgent + 一个确定性工作流 SubAgent。

    report 分支不再 create_agent，改由 run_report_workflow 直接执行（原因见该函数注释）。
    保留 REPORT_SYSTEM_PROMPT 作为设计记录：它记录了"曾经试图用提示词约束顺序"的方案，
    以及该方案为什么失败——面试讲演进过程时这是真实素材。
    """
    return {
        "kb": create_agent(
            model=chat_model,
            tools=[rag_summarize_tool],
            system_prompt=KB_SYSTEM_PROMPT,
        ),
        "utility": create_agent(
            model=chat_model,
            tools=[get_weather, get_user_location],
            system_prompt=UTILITY_SYSTEM_PROMPT,
        ),
    }
