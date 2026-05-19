# config.py：集中管理可调参数
# 好处：
# 1) 统一改动入口（调 chunk、模型、温度等）
# 2) 便于后续接入环境变量 / 配置文件 / A/B 实验

from dataclasses import dataclass


@dataclass(frozen=True)
class QaConfig:
    # LLM（用于生成答案 / rewrite）
    llm_model: str = "qwen-turbo"
    llm_temperature: float = 0.2
    # Embedding（用于向量化 PDF chunk）
    embedding_model: str = "text-embedding-v1"
    # 切分参数：影响召回质量与成本
    chunk_size: int = 800
    chunk_overlap: int = 120
    # 送入 LLM 的上下文最大长度（字符级兜底，避免 token 暴涨）
    context_max_chars: int = 1400
    # Chroma 持久化根目录（不同 PDF 会落在不同子目录）
    chroma_root_dir: str = ".chroma"