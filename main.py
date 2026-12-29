import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk
from langchain_core.tools import create_retriever_tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()
print("intializing")

embedding = OllamaEmbeddings(model="nomic-embed-text:latest", temperature=0)
llm = ChatOllama(model="qwen3:4b", temperature=0, reasoning=False)
vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embedding
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

search_docs = create_retriever_tool(
    retriever,
    name="search_docs",
    description=(
        "Search LangChain and LangGraph Python documentation. "
        "Use this before answering technical questions. "
        "Pass a standalone search query, rewritten with chat history if needed."
    ),
)

SYSTEM_PROMPT = """
You are a documentation assistant for LangChain and LangGraph.

Use search_docs to look up documentation before answering technical questions.
Rewrite follow-up questions into a full search query using chat history.
If the retrieved docs are not enough, say so instead of guessing.
For greetings or non-documentation questions, reply without using the tool.
"""


def get_agent():
    return create_agent(
        llm,
        tools=[search_docs],
        system_prompt=SYSTEM_PROMPT,
    )


def stream_agent_response(agent, messages):
    for token, metadata in agent.stream(
        {"messages": messages},
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") != "model":
            continue
        if not isinstance(token, AIMessageChunk):
            continue
        if token.tool_call_chunks:
            continue
        content = token.content
        if isinstance(content, str) and content:
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str) and part:
                    yield part
                elif isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text") or ""
                    if text:
                        yield text
