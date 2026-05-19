# 知识库问答

一个基于 `LangChain + DashScope + Chroma` 的本地知识库问答项目，支持上传 PDF 后进行检索增强问答。

## 功能

- 上传 PDF 文档
- 基于向量检索召回相关片段
- 支持查询改写
- 支持自适应扩大召回范围
- 支持 Hybrid Rerank
- 基于证据片段生成答案
- 保留会话历史
- 输出轻量级 trace 日志

## 项目结构

```text
.
├── main.py              # Streamlit UI 入口
├── config.py            # 配置
├── storage.py           # PDF 临时存储
├── trace.py             # 轻量 trace
├── utils.py             # 对外调用入口
└── core
    ├── qa_service.py    # 主流程编排
    ├── ingest.py        # PDF 加载与切分
    ├── vectorstore.py   # Chroma 向量库管理
    ├── rewrite.py       # 查询改写与重排
    └── answer.py        # 最终答案生成
```

## 核心流程

一次问答的主链路是：

`main.py`
-> `qa_agent()`
-> `QaService.run()`
-> `PdfBytesStore.store()`
-> `VectorStoreManager.load_or_build()`
-> `QueryRewriter.rewrite()`
-> `RerankPipeline.rerank()` / `retriever.invoke()`
-> `AnswerGenerator.generate()`
-> 更新 `chat_history`

### 1. 上传与存储

- `main.py` 接收 PDF 文件和问题
- `storage.py` 将上传的 PDF 临时落盘
- 通过 `md5` 生成 `file_hash`，用于区分不同文档

### 2. 文档摄入

- `core/ingest.py`
  - `PyMuPDFLoader` 读取 PDF
  - `RecursiveCharacterTextSplitter` 按配置切块

### 3. 向量库管理

- `core/vectorstore.py`
  - 每个 PDF 使用独立的 `Chroma` collection
  - 优先复用已有向量库
  - 不存在时用 chunks 重建并持久化

### 4. 检索与重排

- `core/rewrite.py`
  - `QueryRewriter`：把用户问题改写成更适合检索的查询
  - `RerankPipeline`：执行
    - 向量召回
    - 预过滤
    - Hybrid Rerank
    - LLM Rerank

如果关闭 rerank，则可直接使用 retriever 检索，并支持：

- `adaptive_k`：自动扩大召回 `k`
- `search_type`：检索类型可配置

### 5. 答案生成

- `core/answer.py`
  - 将 `context + chat_history + question` 输入 LLM
  - 要求答案基于上下文回答
  - 答案末尾附引用编号，便于 UI 展示证据来源

## 配置

`config.py` 中主要配置项：

- `llm_model`
- `llm_temperature`
- `embedding_model`
- `chunk_size`
- `chunk_overlap`
- `context_max_chars`
- `chroma_root_dir`

## 运行方式

### 1. 安装依赖

根据代码推断，至少需要：

```bash
pip install streamlit langchain langchain-community langchain-text-splitters pymupdf chromadb
```

### 2. 配置 API Key

运行时需要填写通义千问 API Key。  
可在侧边栏输入，或自行在环境中配置对应凭证。

### 3. 启动

```bash
streamlit run main.py
```

## 关键设计

### 文档隔离

每个 PDF 都使用独立的 `file_hash` 作为标识，避免不同文档之间的向量污染。


### 检索增强问答

答案不是直接让模型自由生成，而是先检索，再将证据片段拼成 `context` 后生成，降低幻觉。

### 轻量 trace

`trace.py` 用 JSON 日志记录一次问答的关键事件，便于排查检索、改写、生成链路问题。

## 已知边界

- 当前是单机本地存储
- PDF 向量库和临时文件都依赖本地文件系统
- 会话历史仅保存在 Streamlit `session_state`
- 重启后临时文件和内存态会丢失

## 适用场景

- 企业内部知识库问答
- PDF 文档问答
- 需要可解释证据来源的检索增强生成场景

