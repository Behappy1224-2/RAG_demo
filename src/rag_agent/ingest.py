from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader

from .config import DATA_DIR, INDEX_DIR, COLLECTION_NAME, EMBED_MODEL


SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md"}


def _iter_files(root: Path) -> List[Path]:
    files: List[Path] = []
    if not root.exists():
        return files
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
    return files


def _load_one(path: Path) -> List[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif ext == ".docx":
        docs = Docx2txtLoader(str(path)).load()
    else:
        docs = TextLoader(str(path), encoding="utf-8").load()

    doc_id = path.stem

    for d in docs:
        md = dict(d.metadata or {})
        md["doc_id"] = doc_id
        md["source"] = str(path)
        md["file_ext"] = ext

        # PyPDFLoader typically stores 0-index page in metadata["page"]
        if ext == ".pdf":
            page0 = md.get("page", md.get("page_number", 0))
            md["page_1"] = int(page0) + 1 if isinstance(page0, int) else 1
        else:
            md["page_1"] = 1

        d.metadata = md

    return docs


def ingest(reset: bool = False) -> int:
    data_root = Path(DATA_DIR)
    index_root = Path(INDEX_DIR)

    if reset and index_root.exists():
        shutil.rmtree(index_root)

    all_docs: List[Document] = []
    files = _iter_files(data_root)
    for f in files:
        all_docs.extend(_load_one(f))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)

    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=EMBED_MODEL),
        persist_directory=INDEX_DIR,
    )
    db.add_documents(chunks)

    print(f"✅ Indexed {len(chunks)} chunks from {len(files)} files into: {INDEX_DIR}")
    return len(chunks)


def main():
    # Minimal CLI: `python -m rag_agent.ingest` or add args later
    ingest(reset=False)


if __name__ == "__main__":
    main()
