# 智扫通 —— 基于 LangChain 的扫地机器人智能客服 Agent

面向扫地机器人售后的智能客服系统：ReAct Agent 编排 7 个业务工具，RAG 检索产品知识库，并自建 70 条评测集对效果做量化验证——已跑完一轮「定位 → 修复 → 复测」闭环，**整体准确率 81.4% → 94.3%，幻觉 7 条 → 1 条**。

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
- 检索默认 topK=3；`chroma.yml` 里 `retrieval_mode` 可切换纯向量 / 混合检索，便于做前后对比
- **混合检索**：BM25（jieba 分词，语料直接复用 Chroma 现有 chunk，不另存一份）与向量召回各取 top10，**RRF** 融合后取 top3；选 RRF 是因为 BM25 分值与余弦距离量纲不同，加权要调参、RRF 只看名次更稳
- 工具查询无结果时返回"知识库中未包含该信息"的明确状态，帮助 Agent 收敛、避免编造

### 4. 评测体系（亮点）
自建 **70 条评测集**（50 条可回答 + 20 条边界），按"要点命中率"口径逐条判定，
并用它做了一轮**从定位到修复的闭环**：

| 指标 | 优化前 | 优化后 |
|---|---|---|
| 可回答题正确 | 41 / 50 | **47 / 50** |
| 边界题正确拒绝 | 16 / 20 | **19 / 20** |
| **整体准确率** | **57 / 70 = 81.4%** | **66 / 70 = 94.3%** |
| 幻觉条数 | 7（10.0%） | **1（1.4%）** |
| 零工具调用 | 13 | 7 |

做法不是直接调 topK，而是先分层定位 9 条错题：**7 条检索结果里已有答案（生成问题）**、
**3 条压根没调用检索工具（路由问题）**、2 条是知识库覆盖问题。据此做了三处改动：

1. **RAG 内层提示词**：从"简洁概括"改为"逐条列全、并列项不许省略、资料没有就明说"——
   原来"X 标配 / S 可选 / C 没有"会被压成一句，上游拿到的信息本身就是残的
2. **主提示词 + 工具描述**：加"知识库优先"规则，产品概念类问题（含"智能体""ReAct"）也必须先检索，
   禁止凭通用常识作答
3. **混合检索**：作为兜底能力保留（检索层全命中 39→40/50），端到端收益不单独归因

同时做了一个**纯检索层评测**（`eval/eval_retrieval.py`，不调用大模型）：
k 从 3 调到 8、加 BM25 融合，关键词命中率都只从 0.900 到 0.920——
说明知识库只有 22 个 chunk 时**召回早已饱和**，"topK 太小"并不是主要瓶颈。

**仍未修复**（如实记录）：BD-09 先说"资料里没有"又补了一句"App 支持 iOS"（仍属幻觉）；
KB-22 把知识库里的"橡胶滚刷"说成"胶毛一体/锯齿状"；KB-50 仍不触发检索；KB-35 只答了木地板没答瓷砖。
下一步是输出侧事实校验（关键名词必须能在检索原文中找到）。详见 `eval/优化报告.md`。

## 项目结构

```
├── agent/                  # Agent 与 7 个工具定义
│   └── tools/middleware.py # 三个自定义中间件
├── rag/                    # 解析 / 切片 / 向量检索 / 混合检索（hybrid_retriever.py）
├── model/                  # 模型工厂（qwen-max + embeddings）
├── config/                 # rag.yml / agent.yml / prompts.yml / chroma.yml
├── prompts/                # 提示词模板
├── data/                   # 产品知识库文档
├── eval/                   # 70 条评测集 + 三套评测脚本 + 判定与优化报告
└── app.py                  # Streamlit 前端
```

## 快速开始

```bash
# 1. 安装依赖并配置 DashScope API Key（走环境变量，不入库）
export DASHSCOPE_API_KEY=sk-your-api-key

# 2. 构建向量库（首次运行，从 data/ 语料重建 chroma_db）
python rag/vector_store.py

# 3. 启动前端
streamlit run app.py

# 4. 评测
python eval/eval_retrieval.py                                   # 纯检索层对比，不烧 token
python eval/run_eval.py --fresh --out raw_results_v2.json       # 全量端到端（70 条，约 14 分钟）
python eval/score_compare.py eval/raw_results.json eval/raw_results_v2.json   # 新旧对比
python eval/run_eval.py --only KB-08,KB-18 --out raw_results_subset.json     # 指定用例回归
```

> 说明：`chroma_db/`（本地向量库）与 `logs/` 不入库，首次运行时自动构建。

## 在线部署（Streamlit Community Cloud）

仓库已含 `requirements.txt`，可直接一键部署：

1. Fork / 推送本仓库到 GitHub
2. 在 [share.streamlit.io](https://share.streamlit.io) 用 GitHub 账号登录 → New app → 选仓库、分支 `main`、主文件 `app.py`
3. 在 App Settings → Secrets 中配置（环境变量方式注入，不落盘）：

   ```toml
   DASHSCOPE_API_KEY = "sk-your-api-key"
   ```

4. 部署完成后 Streamlit 会自动执行 `requirements.txt` 安装；向量库在首次请求触发检索前，需在云端重建一次——最简单的方式是在 Secrets 临时无额外操作，直接用 Streamlit Cloud 的终端不可用，可改为本地构建后临时入库 `chroma_db/`，或在 `app.py` 启动时调用一次 `VectorStoreService().load_document()`（幂等，MD5 去重保证只增量加载）

> 注意：免费层服务器在海外，调用 DashScope 国内端点延迟增加约 200-300ms，功能不受影响。

## License

[MIT](LICENSE)
