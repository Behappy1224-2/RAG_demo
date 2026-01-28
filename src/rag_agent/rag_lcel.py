from typing import List

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma

from .config import INDEX_DIR, COLLECTION_NAME, EMBED_MODEL, CHAT_MODEL


def load_db():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=EMBED_MODEL),
        persist_directory=INDEX_DIR,
    )


def format_docs(docs: List) -> str:
    lines = []
    for d in docs:
        doc_id = d.metadata.get("doc_id", "?")
        page_1 = d.metadata.get("page_1", "?")
        text = (d.page_content or "").replace("\n", " ")
        lines.append(f"[{doc_id}:p{page_1}] {text}")
    return "\n".join(lines)


def build_chain(k: int = 5):
    db = load_db()
    retriever = db.as_retriever(search_kwargs={"k": k})

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Use ONLY the context. Cite sources as [doc_id:pX]. "
         "If insufficient, say you don't know."),
        ("human", "Question:\n{question}\n\nContext:\n{context}\n\nAnswer:")
    ])

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | ChatOpenAI(model=CHAT_MODEL)
        | StrOutputParser()
    )
    return chain, retriever
