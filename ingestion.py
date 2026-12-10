import asyncio
import re
import os
import requests
from dotenv import load_dotenv
from langchain_tavily import TavilyExtract
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore


load_dotenv()
LLMS_TXT = "https://docs.langchain.com/llms.txt"
tavily_extract = TavilyExtract()


def get_documentation_urls() -> list[str]:
    llms_txt = requests.get(LLMS_TXT, timeout=30).text

    python_line = next(
        line for line in llms_txt.splitlines() if "Build / Python" in line
    )

    python_index = re.search(r"\((https://\S+?\.txt)\)", python_line).group(1)

    index = requests.get(python_index, timeout=30).text

    urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)", index)

    return [url for url in urls if "/oss/python/" in url]


def get_chunk_url(urls: list) -> list:
    result = []
    chunk_size = 20
    for i in range(0, len(urls), chunk_size):
        batch = urls[i : i + chunk_size]
        result.append(batch)
    return result


async def get_page_content(urls):
    tasks = []

    for batch in urls:
        task = tavily_extract.ainvoke(input={"urls": batch})
        tasks.append(task)

    result = []
    responses = await asyncio.gather(*tasks)
    for response in responses:
        result.extend(response.get("results"))

    return result


def get_document(documents: list):
    document_data = []
    for doc in documents:
        result = Document(
            page_content=doc["raw_content"], metadata={"source": doc["url"]}
        )
        document_data.append(result)

    return document_data


if __name__ == "__main__":
    url_data = get_documentation_urls()
    urls = get_chunk_url(url_data)
    document = asyncio.run(get_page_content(urls))
    document_data = get_document(document)

    print("splitting")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text = text_splitter.split_documents(document_data)

    print("embedding")
    embedding = OllamaEmbeddings(model="nomic-embed-text:latest", temperature=0)

    PineconeVectorStore.from_documents(
        documents=text,
        embedding=embedding,
        index_name=os.environ["INDEX_NAME"],
        embeddings_chunk_size=20,
        batch_size=20,
    )
