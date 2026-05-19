# answer.py：最终回答生成
# 输入：question + chat_history + context
# 输出：answer（纯文本）
# 设计点：
# - 让模型“只根据 context 回答”，避免胡编
# - 强制引用标注格式 [1][2]，便于 UI 展示溯源

from langchain_community.chat_models import ChatTongyi
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


class AnswerGenerator:
    def __init__(self, llm: ChatTongyi):
        # 把 prompt + model + parser 预先组合起来（构造一次，多次复用）
        self._chain = (
            ChatPromptTemplate.from_messages([
                ("system", "你是一个严谨的论文学习知识库问答助手。只根据给定上下文回答。答案末尾用 [1][2] 标注引用编号。\n\n上下文：\n{context}"),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ])
            | llm
            | StrOutputParser()
        )

    def generate(self, question: str, chat_history, context: str) -> str:
        # input 一定用用户原始问题（不要用 rewrite 后的 search_query）
        # MessagesPlaceholder 需要的是 messages 列表，不是 chat_history 对象
        return self._chain.invoke({"input": question, "chat_history": chat_history.messages, "context": context})