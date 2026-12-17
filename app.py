import streamlit as st
from main import get_chain_retriever
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(
    page_title="Documentation Helper AI",
    page_icon="📚",
    # layout="wide"
)

st.title("Langchain documentation Helper AI")

st.caption("Ask questions about LangChain and LangGraph")


@st.cache_resource
def initialize_chain():
    return get_chain_retriever()


chain = initialize_chain()


# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Display previous messages
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)


question = st.chat_input("Ask a question...")

with st.sidebar:
    st.header("Settings")

    st.write("LLM: gemma3:1b")
    st.write("Embeddings: nomic-embed-text")
    st.write("Vector DB: Pinecone")

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

with st.chat_message("assistant"):
        st.markdown("Hello, I'm a documentation helper AI. Ask me anything about LangChain and LangGraph.")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        result = st.write_stream(
            chain.stream(
                {"question": question, "chat_history": st.session_state.chat_history}
            )
        )
        st.markdown(result)

    st.session_state.chat_history.append(HumanMessage(content=question))
    st.session_state.chat_history.append(AIMessage(content=result))

