import sys
from pathlib import Path

# 计算项目根目录（当前文件在 agent/ 下，往上1级）
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


from langchain.agents import create_agent
from model.factory import chat_model
from util.prompt_loader import load_system_prompts
from agent.tools.agent_tools import (
    rag_summarize_tool,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
    fill_context_for_report,  # 如果未定义，先注释掉
)

# 临时处理 middleware（如果导入失败，使用空列表）
try:
    from agent.tools.middleware import monitor_tool, log_before_model, report_prompt_switch
    middleware = [monitor_tool, log_before_model, report_prompt_switch]
except ImportError:
    middleware = []  # 若中间件未实现，置空


class ReactAgent:
    def __init__(self):
        # 修正1：去除末尾逗号，避免变成元组
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[
                rag_summarize_tool,
                get_weather,
                get_user_location,
                get_user_id,
                get_current_month,
                fetch_external_data,
                fill_context_for_report,  # 如果定义了可添加
            ],
            middleware=middleware,
        )

    def execute_stream(self, query: str):
        input_dict = {
            "messages": [
                {"role": "user", "content": query}
            ]
        }
        # 修正2：使用 stream_mode 参数名
        for chunk in self.agent.stream(input_dict, stream_mode="values", context={"report": False}):
            # 修正3：变量名拼写错误
            latest_message = chunk["messages"][-1]
            content = latest_message.content
            # 修正4：content 可能是字符串或列表，不能直接 split() 后拼接字符串
            if isinstance(content, str):
                yield content + "\n"
            else:
                # 如果 content 是列表，用空格连接
                yield " ".join(content) + "\n"


if __name__ == "__main__":
    agent = ReactAgent()
    for chunk in agent.execute_stream("给我生成我的使用报告"):
        print(chunk, end="", flush=True)

