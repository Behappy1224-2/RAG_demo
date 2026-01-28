from __future__ import annotations

import argparse
from typing import List, Optional, Tuple

from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import INDEX_DIR, COLLECTION_NAME, EMBED_MODEL, CHAT_MODEL, DATA_DIR
from .policies import truncate, enforce


# ----------------------------
# Vector store / retrieval
# ----------------------------
def _vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=EMBED_MODEL),
        persist_directory=INDEX_DIR,
    )


def load_retriever(k: int = 5):
    db = _vectorstore()
    return db.as_retriever(search_kwargs={"k": k})


def format_docs(docs: List[Document]) -> str:
    """Serialize retrieved docs into a compact, citeable format."""
    lines: List[str] = []
    for d in docs:
        doc_id = d.metadata.get("doc_id", "?")
        page_1 = d.metadata.get("page_1", "?")
        text = (d.page_content or "").replace("\n", " ")
        lines.append(f"[{doc_id}:p{page_1}] {text}")
    return "\n".join(lines)


# ----------------------------
# Agent builder (tool loop)
# ----------------------------
def build_agent(mode: str, k: int = 5):
    """
    Builds a create_agent-based tool-loop agent.
    - grounded: forces retrieval + doc-only answers
    - hybrid_agent: agent decides whether to retrieve
    - hybrid_router: the agent is used only when router chooses doc path (but we keep a non-forcing prompt)
    """
    retriever = load_retriever(k=k)

    @tool(response_format="content_and_artifact")
    def retrieve_context(query: str, doc_id: Optional[str] = None) -> Tuple[str, List[Document]]:
        """Retrieve relevant chunks from the local index. Optionally filter by doc_id."""
        docs = retriever.invoke(query)
        if doc_id:
            docs = [d for d in docs if d.metadata.get("doc_id") == doc_id]

        if not docs:
            return "NO_EVIDENCE_FOUND", []

        content = truncate(format_docs(docs))
        return content, docs

    if mode == "grounded":
        system = (
            "You are a document-grounded RAG agent.\n"
            "ALWAYS call retrieve_context at least once before answering.\n"
            "Use ONLY the retrieved context.\n"
            "Cite sources inline as [doc_id:pX].\n"
            "If you cannot find sufficient evidence in the retrieved context, say: \"I don't know.\""
        )
    else:
        # For hybrid_agent and hybrid_router (agent path):
        # allow general knowledge, but tool is available when useful.
        system = (
            "You are a helpful assistant with OPTIONAL access to a document retrieval tool (retrieve_context).\n"
            "First decide which type of question this is:\n"
            "A) Document-grounded question: asks about the indexed documents, mentions file contents, asks for citations/sources, "
            "or needs verification against the documents.\n"
            "B) General knowledge question: can be answered without the indexed documents.\n\n"
            "Policy:\n"
            "- If (A): call retrieve_context at least once, then answer using ONLY the retrieved context and cite as [doc_id:pX]. "
            "If the retrieved context does not contain the answer, say: \"I don't know based on the provided documents.\"\n"
            "- If (B): answer directly from general knowledge in the requested format (e.g., <10 words). "
            "Do NOT call retrieve_context and do NOT include citations.\n"
            "- Never suggest web browsing.\n"
        )

    return create_agent(
        model=ChatOpenAI(model=CHAT_MODEL),
        tools=[retrieve_context],
        system_prompt=system,
    )


# ----------------------------
# Source extraction (for printing)
# ----------------------------
def extract_sources(messages) -> List[dict]:
    sources: List[dict] = []
    for m in messages:
        artifact = getattr(m, "artifact", None)
        if isinstance(artifact, list) and all(isinstance(d, Document) for d in artifact):
            for d in artifact:
                sources.append(
                    {
                        "doc_id": d.metadata.get("doc_id"),
                        "page_1": d.metadata.get("page_1"),
                        "source": d.metadata.get("source"),
                    }
                )
    # Deduplicate for cleaner printing
    uniq = {}
    for s in sources:
        uniq[(s.get("doc_id"), s.get("page_1"), s.get("source"))] = s
    return list(uniq.values())


# ----------------------------
# Hybrid router (separate mode)
# ----------------------------
def route_use_docs(question: str) -> bool:
    """
    Simple deterministic router (only used in --mode hybrid_router).
    This is intentionally simple for teaching; swap for an LLM router later if desired.
    """
    q = (question or "").lower()

    # If user explicitly references documents/sources/pages, use docs.
    hints = [
        "according to", "in the pdf", "in the document", "in the docs",
        "cite", "citation", "source", "page", "p.", "section",
        "from the file", "in file", "document says", "pdf says",
    ]
    if any(h in q for h in hints):
        return True

    # If user mentions a filename stem from DATA_DIR, use docs.
    # (Keeps routing useful when users say "test_file3" etc.)
    try:
        import os
        from pathlib import Path

        data_root = Path(DATA_DIR)
        if data_root.exists():
            for p in data_root.rglob("*"):
                if p.is_file():
                    stem = p.stem.lower()
                    if stem and stem in q:
                        return True
    except Exception:
        pass

    return False


def answer_general(question: str) -> str:
    """Plain LLM answer path (no retrieval)."""
    llm = ChatOpenAI(model=CHAT_MODEL)
    res = llm.invoke(
        [
            {"role": "system", "content": "Answer directly and concisely."},
            {"role": "user", "content": question},
        ]
    )
    return res.content if hasattr(res, "content") else str(res)


# ----------------------------
# Main loop
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Course demo: Agentic RAG modes (grounded / hybrid_router / hybrid_agent).")
    parser.add_argument("--mode", choices=["grounded", "hybrid_router", "hybrid_agent"], default="grounded")
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieval.")
    parser.add_argument("--doc-id", default=None, help="Optional doc_id to filter retrieval results.")
    args = parser.parse_args()

    # Build agent
    # - grounded uses the strict prompt
    # - hybrid_agent + hybrid_router use the non-forcing prompt (router decides path in hybrid_router)
    agent_mode_for_prompt = "grounded" if args.mode == "grounded" else "hybrid_agent"
    agent = build_agent(mode=agent_mode_for_prompt, k=args.k)

    while True:
        q = input("\nQuestion (exit to quit): ").strip()
        if q.lower() in {"exit", "quit"}:
            break

        # Choose path based on mode
        if args.mode == "hybrid_router":
            if route_use_docs(q):
                res = agent.invoke({"messages": [{"role": "user", "content": q}]})
                messages = res.get("messages", [])
                final = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
                final = enforce(final)  # doc-grounded enforcement in doc path
                srcs = extract_sources(messages)
            else:
                final = answer_general(q)  # no citations enforced
                srcs = []
        else:
            # Agent path (tool-loop)
            # grounded enforces citations; hybrid_agent does not.
            res = agent.invoke({"messages": [{"role": "user", "content": q}]})
            messages = res.get("messages", [])
            final = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content

            if args.mode == "grounded":
                final = enforce(final)
            else:
                final = (final or "").strip()

            srcs = extract_sources(messages)

        print("\n--- Answer ---")
        print(final)

        if srcs:
            print("\n--- Sources ---")
            for s in srcs:
                print(f"[{s['doc_id']}:p{s['page_1']}] {s['source']}")


if __name__ == "__main__":
    main()
