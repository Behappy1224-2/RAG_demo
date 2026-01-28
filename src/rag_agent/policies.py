import re

CITATION = re.compile(r"\[[^:\]]+:p\d+\]")

def has_citation(text: str) -> bool:
    return bool(CITATION.search(text or ""))

def enforce(answer: str) -> str:
    text = (answer or "").strip()
    low = text.lower()

    # Allow explicit refusal without citations
    if "don't know" in low or "do not know" in low or "no_evidence_found" in low:
        return text if text else "I don't know based on the provided document."

    if has_citation(text):
        return text

    return (
        "I don't know based on the provided document. "
        "No sufficient evidence was retrieved."
    )


def truncate(text: str, limit: int = 6000) -> str:
    return text if len(text) <= limit else text[:limit] + "\n...[TRUNCATED]"
