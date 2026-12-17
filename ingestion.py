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


async def index_documents_async(
    vectorstore: PineconeVectorStore, documents: list, batch_size: int = 500
):
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    # [[0-500][501-1000][1001-1500][1501-2000][2001-2500][2501-3000][3001-3500][3501-4000][4001-4500][4501-5000]]
    print(f"indexing {len(documents)} chunks in {len(batches)} batches of {batch_size}")

    async def add_batch(batch: list, batch_num: int):
        try:
            await asyncio.to_thread(vectorstore.add_documents, batch)
            print(f"indexed batch {batch_num}/{len(batches)} ({len(batch)} documents)")
            return True
        except Exception as e:
            print(f"failed to index batch {batch_num}: {e}")
            return False

    results = await asyncio.gather(
        *[add_batch(batch, i + 1) for i, batch in enumerate(batches)],
        return_exceptions=True,
    )
    successful = sum(1 for result in results if result is True)
    print(f"indexed {successful}/{len(batches)} batches")


async def main():
    url_data = get_documentation_urls()
    urls = get_chunk_url(url_data)
    document = await get_page_content(urls)
    document_data = get_document(document)

    print("splitting")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(document_data)

    print("embedding")
    embedding = OllamaEmbeddings(model="nomic-embed-text:latest", temperature=0)
    vectorstore = PineconeVectorStore(
        index_name=os.environ["INDEX_NAME"],
        embedding=embedding,
    )
    await index_documents_async(vectorstore, chunks, batch_size=500)


if __name__ == "__main__":
    asyncio.run(main())
