import os
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent.react_agent import ReactAgent
from agent.supervisor_graph import MultiAgent


# ---------- 定义请求/响应模型 ----------
class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    result: str


# ---------- 初始化智能体 ----------
# AGENT_MODE=single（默认，原单 Agent）/ multi（Supervisor + 3 SubAgent）
AGENT_MODE = os.getenv("AGENT_MODE", "single").lower()
agent = MultiAgent() if AGENT_MODE == "multi" else ReactAgent()
print(f"===== agent 初始化成功，模式={AGENT_MODE} =====")

# ---------- 创建 FastAPI 应用 ----------
app = FastAPI(title="智扫机器人 API")


@app.get("/")
def root():
    return {"message": "智扫机器人 API 服务已启动"}


@app.post("/chat", response_model=ChatResponse)
def chat_sync(request: ChatRequest):
    print(f"===== 收到请求，query: {request.query} =====", flush=True)
    try:
        if AGENT_MODE == "multi":
            out = agent.invoke(request.query, thread_id="api-default")
            final_message = out.get("answer", "")
            print(f"[multi] route={out.get('route')} tools={out.get('tools_used')}", flush=True)
        else:
            if agent.agent is None:
                print("agent.agent 是 None!", flush=True)
                return ChatResponse(result="Agent 未正确初始化")

            input_dict = {"messages": [{"role": "user", "content": request.query}]}
            result = agent.agent.invoke(input_dict, context={"report": False})
            messages = result.get("messages") if isinstance(result, dict) else None
            if not messages:
                print("messages 不存在或为空", flush=True)
                return ChatResponse(result="Agent 没有返回消息")
            final_message = messages[-1].content

        if not final_message:
            return ChatResponse(result="Agent 返回了空结果")
        print(f"最终回复: {final_message}", flush=True)
        return ChatResponse(result=final_message)

    except Exception as e:
        print(f"===== 发生异常 =====", flush=True)
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8501)