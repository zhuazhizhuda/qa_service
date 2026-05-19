# storage.py：负责把上传的 PDF bytes 落盘成临时文件
# 说明：
# - LangChain 的 PyMuPDFLoader 需要文件路径
# - 不同请求并发时，用 file_hash 命名可以避免覆盖

import hashlib
import os
from typing import Optional


class PdfBytesStore:
    def save_temp_pdf(self, pdf_bytes: bytes, file_hash: str) -> str:
        path = f"temp_{file_hash}.pdf"
        with open(path, "wb") as f:
            f.write(pdf_bytes)
        return path

    def store(self, uploaded_file) -> str:
        """存储上传的文件并返回文件哈希"""
        # 读取文件内容
        pdf_bytes = uploaded_file.read()

        # 计算文件哈希
        file_hash = hashlib.md5(pdf_bytes).hexdigest()

        # 存储文件
        self.save_temp_pdf(pdf_bytes, file_hash)

        return file_hash

    def load(self, file_hash: str) -> Optional[bytes]:
        """根据文件哈希加载文件内容"""
        temp_path = f"temp_{file_hash}.pdf"
        if os.path.exists(temp_path):
            with open(temp_path, "rb") as f:
                return f.read()
        return None