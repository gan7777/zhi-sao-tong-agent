import sys
from pathlib import Path

from langchain.agents import AgentState

# 修正：计算项目根目录（当前文件在 agent/tools/ 下，往上3级）
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from util.prompt_loader import load_system_prompts,load_report_prompts
from langchain.agents.middleware import wrap_tool_call, before_model, dynamic_prompt, ModelRequest
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from util.logger_handler import logger
from langgraph.runtime import Runtime
from typing import Callable

@wrap_tool_call
def monitor_tool(
        #请求的数据封装
        request:ToolCallRequest,
        #执行的函数本身
        handler:Callable[[ToolCallRequest],ToolMessage | Command],
)->ToolMessage | Command:    #工具执行的监控
    logger.info(f"[tool monitor]执行工具:{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数:{request.tool_call['args']}")

    try:
       result=  handler(request)
       logger.info(f"[tool monitor] 工具{request.tool_call['name']}调用成功")

       if request.tool_call['name']=="file_context_for_report":
           request.runtime.context["report"]=True

       return result
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败,原因:{str(e)}")
        raise e

@before_model
def log_before_model(
        state:AgentState,

        runtime:Runtime
):   #在模型执行前输出日志
    logger.info(f"[log_before_model]即将调用模型，带有{len(state['messages'])}条消息。")
    logger.debug(f"[log_before_model]{type(state['messages'][-1]).__name__} | {state['messages'][-1].content.split()}")

    return None


@dynamic_prompt
def report_prompt_switch(
    request:ModelRequest
):     #动态切换提示词
    is_report=request.runtime.context.get("report",False)
    if is_report:
        return load_report_prompts()

    return load_system_prompts()




