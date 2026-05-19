# ingest.py：PDF 文档加载 + 切分
# 关键点：
# - 切分粒度决定“检索召回质量”与“回答是否够准”
# - overlap 可以减少边界信息丢失

from typing import List

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import QaConfig


class PdfIngestor:
    def __init__(self, cfg: QaConfig):
        self._cfg = cfg

    def load(self, pdf_path: str) -> List[Document]:
        # 每页一个 Document，metadata 内通常包含 page/source 等
        return PyMuPDFLoader(pdf_path).load()

    def split(self, docs: List[Document]) -> List[Document]:
        # 这里使用递归字符切分，中文场景相对稳健
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._cfg.chunk_size,
            chunk_overlap=self._cfg.chunk_overlap,
            is_separator_regex=True,
            keep_separator=False,
            separators=["(?<=。)", "(?<=！)", "(?<=？)", "(?<=；)", "(?<=，)", " "],
        )
        return splitter.split_documents(docs)

    def ingest(self, pdf_bytes: bytes) -> List[Document]:
        """从 PDF 字节数据加载并切分文档"""
        import tempfile
        import os

        # 创建临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        try:
            # 加载文档
            docs = self.load(tmp_path)
            # 切分文档
            chunks = self.split(docs)
            return chunks
        finally:
            # 清理临时文件
            os.unlink(tmp_path)