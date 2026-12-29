import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from main import get_agent, stream_agent_response

st.set_page_config(
    page_title="Documentation Helper AI",
    page_icon=":material/menu_book:",
)

st.title("Langchain documentation Helper AI")

st.caption("Ask questions about LangChain and LangGraph")


@st.cache_resource
def initialize_agent():
    return get_agent()


agent = initialize_agent()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

question = st.chat_input("Ask a question...", submit_mode="disable")

with st.sidebar:
    st.header("Settings")

    st.write("LLM: qwen3:4b")
    st.write("Embeddings: nomic-embed-text")
    st.write("Vector DB: Pinecone")
    st.write("Architecture: Agentic RAG")

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

if not st.session_state.chat_history:
    with st.chat_message("assistant"):
        st.markdown(
            "Hello, I'm a documentation helper AI. Ask me anything about LangChain and LangGraph."
        )

if question:
    with st.chat_message("user"):
        st.markdown(question)

    messages = [*st.session_state.chat_history, HumanMessage(content=question)]

    with st.chat_message("assistant"):
        result = st.write_stream(stream_agent_response(agent, messages))

    st.session_state.chat_history.append(HumanMessage(content=question))
    st.session_state.chat_history.append(AIMessage(content=result or ""))
