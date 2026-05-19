# qa_service.py：主服务类，整合所有组件
# - 协调 PDF 处理、向量库、检索（rewrite + rerank）、生成等组件
# - 提供统一的 run 接口给 utils.py 调用

from typing import Any, Dict, Callable, List

from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings

from config import QaConfig
from ingest import PdfIngestor
from vectorstore import VectorStoreManager
from answer import AnswerGenerator
from storage import PdfBytesStore
from rewrite import QueryRewriter, RerankPipeline, RetrievedEvidence


class QaService:
    def __init__(self, cfg: QaConfig):
        self._cfg = cfg

    def _retrieve_docs_adaptive_k(
        self,
        *,
        vectorstore,
        query: str,
        search_type: str,
        k_start: int,
        k_step: int,
        k_max: int,
        min_pages_covered: int,
    ):
        """自适应扩大 k：从小 k 开始，覆盖不足则逐步扩大，直到达标或到上限。"""

        def _pages_covered(docs) -> int:
            pages = {d.metadata.get("page") for d in docs if d.metadata}
            pages = {p for p in pages if p is not None}
            return len(pages)

        cur_k = max(1, min(k_start, k_max))
        last_docs = []
        while True:
            retriever = vectorstore.as_retriever(
                search_type=search_type,
                search_kwargs={"k": cur_k}
            )
            docs = retriever.invoke(query)
            last_docs = docs

            if _pages_covered(docs) >= min_pages_covered:
                return docs, cur_k

            if cur_k >= k_max:
                return docs, cur_k

            cur_k = min(cur_k + k_step, k_max)

        return last_docs, cur_k

    def run(self, dashscope_api_key: str, get_session_history: Callable,
            uploaded_file, question: str, *, search_type: str = "similarity",
            top_k: int = 4, enable_rewrite: bool = True,
            enable_rerank: bool = True,
            adaptive_k: bool = True,
            k_start: int = 4,
            k_step: int = 4,
            k_max: int = 24,
            min_pages_covered: int = 3) -> Dict[str, Any]:
        """
        运行完整的 QA 流程
        
        Args:
            enable_rewrite: 是否启用查询改写
            enable_rerank: 是否启用完整 Rerank Pipeline（否则使用简单检索）
            adaptive_k: 是否启用“自适应扩大 k”（省成本 + 覆盖兜底）
            k_start: 从小 k 开始检索（先省成本）
            k_step: 覆盖不足时每次扩大多少
            k_max: 最大 k 上限（避免无限扩大）
            min_pages_covered: 覆盖度阈值：至少命中多少个不同 page（用页数做“覆盖度”更直观）
        """

        # 1. 初始化组件
        embeddings = DashScopeEmbeddings(
            model=self._cfg.embedding_model,
            dashscope_api_key=dashscope_api_key
        )

        llm = ChatTongyi(
            model=self._cfg.llm_model,
            temperature=self._cfg.llm_temperature,
            dashscope_api_key=dashscope_api_key
        )

        # 2. 处理 PDF
        pdf_store = PdfBytesStore()
        file_hash = pdf_store.store(uploaded_file)

        # 3. 加载或构建向量库
        ingestor = PdfIngestor(self._cfg)
        vector_manager = VectorStoreManager(self._cfg, embeddings)

        try:
            vectorstore = vector_manager.load_or_build(file_hash)
            if vectorstore._collection.count() > 0:
                pass
            else:
                raise ValueError("向量库无数据")
        except (ValueError, Exception):
            pdf_bytes = pdf_store.load(file_hash)
            chunks = ingestor.ingest(pdf_bytes)
            vectorstore = vector_manager.load_or_build(file_hash, chunks)

        # 4. 查询改写（可选）
        chat_history = get_session_history("default")
        search_query = question
        if enable_rewrite:
            rewriter = QueryRewriter(llm)
            search_query = rewriter.rewrite(question, chat_history)

        # 5. 检索（带完整 Rerank Pipeline）
        evidence_list: List[RetrievedEvidence] = []
        context = ""
        
        if enable_rerank:
            # 使用完整的 Rerank Pipeline（rewrite.py 中实现）
            rerank_pipeline = RerankPipeline(llm, self._cfg)
            evidence_list, context = rerank_pipeline.rerank(
                query=search_query,
                vectorstore=vectorstore,
                recall_k=30,      # 初始召回 30 条
                hybrid_top_m=12,  # Hybrid 后保留 12 条
                final_top_n=top_k # LLM 精排后保留 top_k 条（默认 4）
            )
        else:
            if adaptive_k:
                docs, _ = self._retrieve_docs_adaptive_k(
                    vectorstore=vectorstore,
                    query=search_query,
                    search_type=search_type,
                    k_start=k_start,
                    k_step=k_step,
                    k_max=k_max,
                    min_pages_covered=min_pages_covered,
                )
            else:
                retriever = vectorstore.as_retriever(
                    search_type=search_type,
                    search_kwargs={"k": top_k}
                )
                docs = retriever.invoke(search_query)

            context = "\n\n".join([doc.page_content for doc in docs])

        # 6. 生成答案
        answer_generator = AnswerGenerator(llm)
        answer = answer_generator.generate(question, chat_history, context)

        # 7. 更新对话历史
        chat_history.add_user_message(question)
        chat_history.add_ai_message(answer)

        # 8. 返回完整结果（包含证据列表供 UI 展示引用）
        return {
            "answer": answer,
            "context": context,
            "evidence": evidence_list,  # 结构化证据（含来源、页码、分数）
            "search_query": search_query, 
            "rewritten": enable_rewrite and (search_query != question),
        }