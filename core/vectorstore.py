# vectorstore.py：向量库“复用 or 新建”的核心逻辑

import os
from typing import List, Optional

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config import QaConfig


class VectorStoreManager:
    def __init__(self, cfg: QaConfig, embeddings: DashScopeEmbeddings):
        self._cfg = cfg
        self._embeddings = embeddings

    def _persist_dir(self, file_hash: str) -> str:
        # 每个 PDF 独立一个目录，避免“串库/污染”
        return os.path.join(self._cfg.chroma_root_dir, f"pdf_{file_hash}")

    def _collection_name(self, file_hash: str) -> str:
        # collection_name 也用 file_hash 隔离
        return f"pdf_qa_{file_hash}"

    def load_or_build(self, file_hash: str, chunks: Optional[List[Document]] = None) -> Chroma:
        persist_dir = self._persist_dir(file_hash)
        collection_name = self._collection_name(file_hash)
        store = Chroma(
            collection_name=collection_name,
            embedding_function=self._embeddings,
            persist_directory=persist_dir,
        )
        try:
            # Chroma 内部 collection count > 0 代表已经有向量数据，可直接复用
            if store._collection.count() > 0:
                return store
        except Exception:
            # 这里做兜底：某些版本/环境可能无法访问 _collection
            pass
        if not chunks:
            raise ValueError("向量库不存在且未提供 chunks，无法建库")
        # 首次建库：from_documents 会自动 embed 并写入向量库
        store = Chroma.from_documents(
            chunks, self._embeddings,
            collection_name=collection_name,
            persist_directory=persist_dir,
        )
        try:
            # persist 将向量落盘，下一次可直接复用
            store.persist()
        except Exception:
            pass
        return store