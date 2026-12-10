from operator import itemgetter
import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
# from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
print("intializing")

embedding = OllamaEmbeddings(model="nomic-embed-text:latest", temperature=0)
llm = ChatOllama(model="gemma3:1b", temperature=0)
vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embedding
)


retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
        You are a documentation assistant.
        Answer questions based on the following context.

        Context:
        {context}

        If there is insufficient information, say so.
        """,
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


def format_doc(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_chain_retriever():
    chain_retriever = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_doc
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return chain_retriever


# if __name__ == "__main__":
#     chat_history = []

#     while True:
#         question = "What is the difference between a Store and a Checkpointer?"
#         chain = get_chain_retriever()

#         if question == "exit":
#             break

#         result = chain.invoke({"question": question, "chat_history": chat_history})
#         chat_history.append(HumanMessage(content=question))
#         chat_history.append(AIMessage(content=result))

