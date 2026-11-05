# 智扫通 —— 基于 LangChain 的扫地机器人智能客服 Agent

面向扫地机器人售后的智能客服系统：ReAct Agent 编排 7 个业务工具，RAG 检索产品知识库，并自建 70 条评测集对效果做量化验证与短板定位。

## 技术栈

Python 3.11 · LangChain（`create_agent`）· Chroma（向量库）· 通义千问 qwen-max + text-embedding-v4 · Streamlit

## 核心特性

### 1. ReAct 智能体
- 基于 LangChain `create_agent` 编排 7 个业务工具：知识库检索 / 天气 / 定位 / 用户 ID / 月份 / 外部数据 / 报告填充
- "思考 → 行动 → 观察"闭环，多轮工具串联回答复合问题
- 工具以 `@tool` 声明，由描述与类型注解自动生成 JSON Schema 供模型决策调用与传参
- 零参数工具设计（如"获取当前时间/用户身份"），防止模型瞎猜参数

### 2. 三个自定义 Middleware
- `@wrap_tool_call`：工具调用环绕处理（日志与异常兜底）
- `@before_model`：模型调用前注入运行时上下文
- `@dynamic_prompt`：按 `runtime.context["report"]` 动态切换报告生成提示词

### 3. RAG 知识库
- 文档解析 → 200 字符切片（overlap 20）→ text-embedding-v4 向量化 → Chroma 入库
- 检索 topK=3，知识库覆盖产品功能、型号选型、故障处理、使用维护等 5 类文档
- 工具查询无结果时返回结构化友好文案（而非空值），帮助 Agent 循环收敛、避免幻觉

### 4. 评测体系（亮点）
自建 **70 条评测集**，按"要点命中率"口径逐条人工判定：

| 口径 | 数值 |
|---|---|
| 知识库问答正确 | 41 条 |
| 边界问题正确拒答 | 16 条 |
| **整体命中率** | **57 / 70 = 81.4%** |
| 幻觉率 | 7 / 70 = 10% |

基于 bad case 定位到两类真实短板（已定位、未修复）：
1. topK=3 导致跨片段的多跳对比题召回不全
2. 部分问题未触发检索工具

改进方向：混合检索（BM25 + 向量 + RRF 融合）、引入 cross-encoder 重排、优化工具描述提升触发率。

## 项目结构

```
├── agent/            # Agent 与 7 个工具定义
├── middleware.py     # 三个自定义中间件
├── rag/              # 解析 / 切片 / 向量检索
├── model/            # 模型工厂（qwen-max + embeddings）
├── config/           # rag.yml / agent.yml / prompts.yml / chroma.yml
├── prompts/          # 提示词模板
├── data/             # 产品知识库文档
├── eval/             # 70 条评测集 + run_eval.py + 判定产物
└── app.py            # Streamlit 前端
```

## 快速开始

```bash
# 1. 安装依赖并配置 DashScope API Key（走环境变量，不入库）
export DASHSCOPE_API_KEY=sk-your-api-key

# 2. 构建向量库（首次运行）
# 3. 启动前端
streamlit run app.py

# 4. 跑评测
python eval/run_eval.py
```

> 说明：`chroma_db/`（本地向量库）与 `logs/` 不入库，首次运行时自动构建。
