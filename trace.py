# trace.py：轻量级 trace（可观测性）
# 目标：在不引入复杂链路追踪系统的情况下，做到“能排查问题、能看耗时、能关联一次请求”。

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict


logger = logging.getLogger("pdf_qa")
if not logger.handlers:
    # 只在没有 handler 时配置，避免在 notebook/多次 import 时重复打印
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@dataclass
class Trace:
    # trace_id：一次问答请求的唯一标识（用于串联所有日志）
    trace_id: str
    # pdf_hash：当前 PDF 的内容 hash（用于定位“是哪份 PDF 的问题”）
    pdf_hash: str
    # extra：附加维度（检索策略、top_k 等）
    extra: Dict[str, Any]

    def log(self, event: str, **kwargs) -> None:
        # 输出 JSON：更利于后续被 log pipeline / ELK / Loki 收集与检索
        payload = {"event": event, "trace_id": self.trace_id, "pdf": self.pdf_hash, **self.extra, **kwargs}
        logger.info(json.dumps(payload, ensure_ascii=False))