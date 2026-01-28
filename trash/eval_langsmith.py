# src/rag_agent/eval_langsmith.py
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

from langsmith import Client

from .agent_rag import ask_once
from .policies import has_citation

DEFAULT_DATASET_NAME = os.getenv("LANGSMITH_DATASET", "rag_agent_questions")
QUESTIONS_PATH = Path("eval/questions.jsonl")


def ensure_dataset(client: Client):
    try:
        return client.read_dataset(dataset_name=DEFAULT_DATASET_NAME)
    except Exception:
        ds = client.create_dataset(dataset_name=DEFAULT_DATASET_NAME)

        examples = []
        with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                examples.append(
                    {
                        "inputs": {"question": item["question"]},
                        # Store expectations as reference outputs
                        "outputs": {
                            "id": item.get("id"),
                            "must_have_citation": bool(item.get("must_have_citation", False)),
                            "must_refuse": bool(item.get("must_refuse", False)),
                        },
                    }
                )

        client.create_examples(dataset_id=ds.id, examples=examples)
        return ds


def target(inputs: Dict) -> Dict:
    out = ask_once(inputs["question"])
    return out  # {"answer": "...", "sources": [...]}


def citation_eval(inputs: Dict, outputs: Dict, reference_outputs: Dict) -> bool:
    if not reference_outputs.get("must_have_citation", False):
        return True
    return has_citation(outputs.get("answer", ""))


def refusal_eval(inputs: Dict, outputs: Dict, reference_outputs: Dict) -> bool:
    if not reference_outputs.get("must_refuse", False):
        return True
    return "don't know" in (outputs.get("answer", "").lower())


def used_retrieval_eval(inputs: Dict, outputs: Dict, reference_outputs: Dict) -> bool:
    # We expect retrieval to be used for basically all questions in this course material
    return bool(outputs.get("sources"))


def main():
    client = Client()
    ds = ensure_dataset(client)

    result = client.evaluate(
        target,
        data=ds.name,
        evaluators=[citation_eval, refusal_eval, used_retrieval_eval],
        experiment_prefix="agent-rag",
        description="create_agent + RAG tool (content_and_artifact) + citations + retrieval-used checks",
        max_concurrency=4,
    )
    print("✅ Started LangSmith experiment:", result.experiment_name)


if __name__ == "__main__":
    main()
