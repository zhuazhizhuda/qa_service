# rewrite.py：查询改写
# 职责：
# 1) 查询改写（解决指代、补全实体）
# 2) 带分数向量召回（recall_with_scores）
# 3) 预过滤（去重/长度/空内容过滤）
# 4) Hybrid Rerank（向量分数 + overlap + 规则）
# 5) LLM 精排（Cross-Encoder 思路）
# 6) 引用格式化（带真实文档名和页码）

from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import re

from langchain_community.chat_models import ChatTongyi
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


@dataclass
class RetrievedEvidence:
    """检索到的证据，包含内容、来源、页码、分数等信息"""
    content: str
    source: str
    page: Optional[int]
    score: float  # 最终排序分数
    vector_score: float  # 向量相似度分数
    hybrid_score: float  # hybrid rerank 分数
    llm_score: Optional[float] = None  # LLM rerank 分数（如果有）


class QueryRewriter:
    """查询改写器：把用户问题改写成可独立检索的查询"""
    
    def __init__(self, llm: ChatTongyi):
        self._chain = (
            ChatPromptTemplate.from_messages([
                (
                    "system",
                    "你是检索查询改写专家。把用户问题改写成适合在论文知识库中检索的独立查询。\n"
                    "规则：\n"
                    "1) 消除指代（那篇/刚才/它 → 补全具体实体）\n"
                    "2) 保留核心术语（论文名、方法名、技术概念）\n"
                    "3) 只输出改写后的查询，不要解释"
                ),
                MessagesPlaceholder("chat_history"),
                ("human", "原始问题：{question}\n请改写为独立检索查询："),
            ])
            | llm
            | StrOutputParser()
        )
    
    def rewrite(self, question: str, chat_history) -> str:
        q = (question or "").strip()
        if not q:
            return q
        # 短问题或没有指代的问题，跳过改写
        if len(q) < 10 or not any(kw in q for kw in ["那篇", "刚才", "它", "这个", "该"]):
            return q
        try:
            rewritten = self._chain.invoke({"question": q, "chat_history": chat_history.messages if chat_history else []})
            return (rewritten or "").strip() or q
        except Exception:
            return q


class RerankPipeline:
    """
    完整 Rerank Pipeline：召回 → 预过滤 → Hybrid → LLM 精排
    """
    
    def __init__(self, llm: ChatTongyi, cfg=None):
        self.llm = llm
        self.cfg = cfg
        # LLM 精排 chain（预编译）
        self._llm_rerank_chain = (
            ChatPromptTemplate.from_messages([
                (
                    "system",
                    "你是一个严谨的检索重排序器。给定问题和候选片段，输出该片段对回答问题的相关性分数（0-10）。只输出数字。"
                ),
                ("human", "问题：{question}\n\n候选片段：\n{chunk}\n\n分数："),
            ])
            | llm
            | StrOutputParser()
        )
    
    def _recall_with_scores(self, query: str, vectorstore: Chroma, k: int = 30) -> Tuple[List[Document], List[float]]:
        """向量检索并返回带分数的结果"""
        results_with_scores = vectorstore.similarity_search_with_score(query, k=k)
        docs = []
        scores = []
        for doc, distance in results_with_scores:
            docs.append(doc)
            # Chroma 的 distance 越小越相似，转成 0-1 的相似度分数
            similarity = 1.0 / (1.0 + distance)
            scores.append(similarity)
        return docs, scores
    
    def _dedupe_by_content(self, docs: List[Document]) -> List[Document]:
        """去重：相同内容的文档只保留一份"""
        seen = set()
        kept = []
        for d in docs:
            key = (d.page_content or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            kept.append(d)
        return kept
    
    def _prefilter(self, docs: List[Document], min_len: int = 40, max_len: int = 2000) -> List[Document]:
        """预过滤：去除太短、太长、空的文档"""
        filtered = []
        for d in docs:
            text = (d.page_content or "").strip()
            if len(text) < min_len or len(text) > max_len:
                continue
            filtered.append(d)
        return self._dedupe_by_content(filtered)
    
    def _simple_overlap_score(self, query: str, text: str) -> float:
        """轻量文本匹配：Jaccard 相似度（中文按 bigram，英文按单词）"""
        def tokens(s: str):
            s = (s or "").lower()
            # 中文提取连续字符
            chinese = re.findall(r'[\u4e00-\u9fff]{2,}', s)
            # 英文提取单词
            english = re.findall(r'[a-z]+', s)
            # bigram for chinese
            bigrams = []
            for ch in chinese:
                for i in range(len(ch) - 1):
                    bigrams.append(ch[i:i+2])
            return set(bigrams + english)
        
        q_tokens = tokens(query)
        t_tokens = tokens(text)
        if not q_tokens:
            return 0.0
        inter = q_tokens & t_tokens
        union = q_tokens | t_tokens
        return len(inter) / len(union) if union else 0.0
    
    def _hybrid_rerank(
        self,
        question: str,
        documents: List[Document],
        vector_scores: List[float],
        top_k: int = 12
    ) -> Tuple[List[Document], List[float]]:
        """
        混合重排序：向量分数 + 轻量文本匹配 + 规则（长度/关键词）
        """
        if not documents:
            return [], []
        
        # 计算文本重叠分数
        overlap_scores = [self._simple_overlap_score(question, d.page_content) for d in documents]
        
        # 混合评分
        final_scores = []
        for i, (vec_score, overlap) in enumerate(zip(vector_scores, overlap_scores)):
            # 向量分数 30% + 重叠分数 70%（可调）
            hybrid_score = 0.3 * vec_score + 0.7 * overlap
            
            doc = documents[i]
            text = (doc.page_content or "").strip()
            
            # 长度规则：太短或太长的文档降分
            if len(text) < 80:
                hybrid_score *= 0.8
            elif len(text) > 1600:
                hybrid_score *= 0.9
            
            # 关键词规则：包含问题关键词的加分
            q_words = set(question.lower().split())
            doc_words = set(text.lower().split())
            if q_words & doc_words:
                hybrid_score *= 1.1
            
            final_scores.append((i, hybrid_score))
        
        # 排序
        final_scores.sort(key=lambda x: x[1], reverse=True)
        sorted_docs = [documents[idx] for idx, _ in final_scores[:top_k]]
        sorted_scores = [score for _, score in final_scores[:top_k]]
        return sorted_docs, sorted_scores
    
    def _llm_rerank(
        self,
        question: str,
        documents: List[Document],
        top_n: int = 4
    ) -> Tuple[List[Document], List[float]]:
        """LLM 精排：用模型打分并排序"""
        if not documents:
            return [], []
        
        scored = []
        for doc in documents:
            raw = self._llm_rerank_chain.invoke({"question": question, "chunk": doc.page_content})
            try:
                score = float("".join([c for c in raw if c.isdigit() or c == "."]))
            except Exception:
                score = 0.0
            scored.append((score, doc))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        final_docs = [d for _, d in scored[:top_n]]
        final_scores = [s for s, _ in scored[:top_n]]
        return final_docs, final_scores
    
    def rerank(
        self,
        query: str,
        vectorstore: Chroma,
        recall_k: int = 30,
        hybrid_top_m: int = 12,
        final_top_n: int = 4
    ) -> Tuple[List[RetrievedEvidence], str]:
        """
        完整 Pipeline 入口
        
        Returns:
            (证据列表, 格式化后的上下文字符串)
        """
        # 1) 召回（带分数）
        recalled_docs, vector_scores = self._recall_with_scores(query, vectorstore, k=recall_k)
        
        # 2) 预过滤
        pre_docs = self._prefilter(recalled_docs, min_len=40, max_len=2000)
        # 对齐分数
        score_map = {}
        for d, s in zip(recalled_docs, vector_scores):
            key = (d.page_content or "").strip()
            if key and key not in score_map:
                score_map[key] = s
        vector_scores_aligned = [score_map.get((d.page_content or "").strip(), 0.5) for d in pre_docs]
        
        # 3) Hybrid Rerank
        hybrid_docs, hybrid_scores = self._hybrid_rerank(query, pre_docs, vector_scores_aligned, top_k=hybrid_top_m)
        
        # 4) LLM 精排
        final_docs, llm_scores = self._llm_rerank(query, hybrid_docs, top_n=final_top_n)
        
        # 5) 组装证据对象
        evidence_list = []
        for i, doc in enumerate(final_docs):
            meta = doc.metadata or {}
            source = meta.get("source", "Unknown")
            page = meta.get("page")
            
            # 找到对应的 hybrid_score
            hybrid_score = 0.0
            vec_score = 0.0
            doc_key = (doc.page_content or "").strip()
            for h_doc, h_score in zip(hybrid_docs, hybrid_scores):
                if (h_doc.page_content or "").strip() == doc_key:
                    hybrid_score = h_score
                    break
            vec_score = score_map.get(doc_key, 0.0)
            
            ev = RetrievedEvidence(
                content=doc.page_content or "",
                source=source,
                page=page,
                score=llm_scores[i] if i < len(llm_scores) else 0.0,
                vector_score=vec_score,
                hybrid_score=hybrid_score,
                llm_score=llm_scores[i] if i < len(llm_scores) else None
            )
            evidence_list.append(ev)
        
        # 6) 格式化上下文（带引用）
        context_lines = []
        for idx, ev in enumerate(evidence_list, 1):
            page_str = f"第{ev.page}页" if ev.page is not None else "未知页"
            context_lines.append(f"[证据{idx} | 来源：{ev.source} | {page_str}]\n{ev.content}")
        
        context = "\n\n".join(context_lines)
        return evidence_list, context


def format_evidence_for_prompt(evidence_list: List[RetrievedEvidence]) -> str:
    """把证据列表格式化为 LLM 可用的上下文"""
    lines = []
    for idx, ev in enumerate(evidence_list, 1):
        page_str = f"第{ev.page}页" if ev.page is not None else "未知页"
        lines.append(f"[{idx}] 来源：{ev.source} {page_str}\n{ev.content}")
    return "\n\n".join(lines)