import streamlit as st
from langchain_community.chat_message_histories import ChatMessageHistory
from utils import qa_agent


def get_session_history(session_id: str):
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = ChatMessageHistory()
    return st.session_state["chat_history"]


# 侧边栏：输入通义千问 API Key
with st.sidebar:
    dashscope_api_key = st.text_input("请输入通义千问 API密钥：", type="password")
    st.markdown("[获取通义千问 API key](https://dashscope.console.aliyun.com/apiKey)")


# 上传 PDF 文件
uploaded_file = st.file_uploader("上传你的PDF文件：", type="pdf")

# 输入对 PDF 的问题
question = st.text_input("对PDF的内容进行提问", disabled=not uploaded_file)


# 如果没有 API Key，先给出提示
if uploaded_file and question and not dashscope_api_key:
    st.info("请输入你的通义千问 API密钥")


# 当文件、问题、API Key 都准备好后，执行问答
if uploaded_file and question and dashscope_api_key:
    with st.spinner("AI正在思考中，请稍等..."):
        response = qa_agent(
            dashscope_api_key,
            get_session_history,
            uploaded_file,
            question,
        )

    st.write("### 答案")
    st.write(response["answer"])

# 展示历史对话
if "chat_history" in st.session_state:
    with st.expander("历史消息"):
        for msg in st.session_state["chat_history"].messages:
            st.write(msg.content)