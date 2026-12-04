import streamlit as st

# 设置页面标题和图标（这会覆盖浏览器标签和标题栏）
st.set_page_config(page_title="智扫通机器人智能客服", page_icon="🤖")

# 云端部署兜底：向量库不存在时首次启动自动构建
# （load_document 按 MD5 去重幂等；本地已有 chroma_db 时此分支直接跳过）
from pathlib import Path
from util.config_handler import chroma_conf
from util.path_tool import get_abs_path

if not Path(get_abs_path(chroma_conf["persist_directory"])).exists():
    st.info("首次启动：正在构建向量知识库（约需数十秒）…")
    from rag.vector_store import VectorStoreService
    VectorStoreService().load_document()
    st.rerun()

import os
from agent.react_agent import ReactAgent
from agent.supervisor_graph import MultiAgent

# AGENT_MODE=single（默认，原单 Agent）/ multi（Supervisor + 3 SubAgent）
# 两个类都实现 execute_stream，UI 层无需区分
AGENT_MODE = os.getenv("AGENT_MODE", "single").lower()
st.title("智扫通机器人智能客服" + (" · 多 Agent 模式" if AGENT_MODE == "multi" else ""))
st.divider()

# 1. 初始化智能体（只创建一次）
if "agent" not in st.session_state:
    st.session_state["agent"] = MultiAgent() if AGENT_MODE == "multi" else ReactAgent()

# 2. 初始化消息历史（只创建一次）
if "message" not in st.session_state:
    st.session_state["message"] = []

# 3. 显示历史消息
for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# 4. 用户输入框（页面底部）
prompt = st.chat_input("请输入您的问题...")

if prompt:
    # ----- 显示用户消息 -----
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    # ----- 准备流式响应 -----
    response_messages = []  # 用于收集所有片段

    with st.spinner("智能客服思考中..."):
        # 调用智能体的流式生成器
        res_stream = st.session_state["agent"].execute_stream(prompt)

        # 辅助生成器：将片段添加到缓存列表，同时逐块产出
        def capture(generator, cache_list):
            for chunk in generator:
                cache_list.append(chunk)  # 保存到列表供后续拼接
                yield chunk               # 逐块输出给 write_stream

        # 显示流式回复（write_stream 自动处理打字效果）
        full_response = st.chat_message("assistant").write_stream(
            capture(res_stream, response_messages)
        )

        # 如果 write_stream 返回 None（取决于 streamlit 版本），手动拼接所有片段
        if full_response is None:
            full_response = "".join(response_messages)

        # ----- 保存完整回复到历史 -----
        st.session_state["message"].append({"role": "assistant", "content": full_response})