from typing import Any, Dict

from config import QaConfig
from qa_service import QaService


def qa_agent(dashscope_api_key: str, get_session_history, uploaded_file,
             question: str, *, search_type: str = "similarity",
             top_k: int = 4, enable_rewrite: bool = True,
             adaptive_k: bool = True,
             k_start: int = 4,
             k_step: int = 4,
             k_max: int = 24,
             min_pages_covered: int = 3) -> Dict[str, Any]:
  
    cfg = QaConfig()
    return QaService(cfg).run(
        dashscope_api_key=dashscope_api_key,
        get_session_history=get_session_history,
        uploaded_file=uploaded_file,
        question=question,
        search_type=search_type,
        top_k=top_k,
        enable_rewrite=enable_rewrite,
        adaptive_k=adaptive_k,
        k_start=k_start,
        k_step=k_step,
        k_max=k_max,
        min_pages_covered=min_pages_covered,
    )