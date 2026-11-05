import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent.react_agent import ReactAgent


# ---------- 定义请求/响应模型 ----------
class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    result: str


# ---------- 初始化智能体 ----------
agent = ReactAgent()
print("===== agent 是否初始化成功？ =====")
print(agent)  # 打印 agent 对象
print(agent.agent)  # 打印内部 agent 属性（如果有）

# ---------- 创建 FastAPI 应用 ----------
app = FastAPI(title="智扫机器人 API")


@app.get("/")
def root():
    return {"message": "智扫机器人 API 服务已启动"}


@app.post("/chat", response_model=ChatResponse)
def chat_sync(request: ChatRequest):
    print(f"===== 收到请求，query: {request.query} =====", flush=True)
    try:
        # 检查 agent.agent 是否存在
        if agent.agent is None:
            print("agent.agent 是 None!", flush=True)
            return ChatResponse(result="Agent 未正确初始化")

        input_dict = {"messages": [{"role": "user", "content": request.query}]}
        print(f"input_dict: {input_dict}", flush=True)

        # 调用 Agent
        result = agent.agent.invoke(input_dict, context={"report": False})
        print(f"invoke 返回结果类型: {type(result)}", flush=True)
        print(f"invoke 返回内容: {result}", flush=True)

        # 检查 result 是否为空
        if result is None:
            print("result 是 None!", flush=True)
            return ChatResponse(result="Agent 返回了空结果")

        # 安全获取 messages
        messages = result.get("messages") if isinstance(result, dict) else None
        if not messages:
            print("messages 不存在或为空", flush=True)
            return ChatResponse(result="Agent 没有返回消息")

        final_message = messages[-1].content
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