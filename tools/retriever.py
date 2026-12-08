import os
import json
import numpy as np

from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings


load_dotenv()


KNOWLEDGE_PATH = (
    Path(__file__).resolve().parent.parent
    / "knowledge"
    / "statistics.json"
)


@lru_cache(maxsize=1)
def initialize_knowledge_base():

    with open(KNOWLEDGE_PATH, "r") as file:
        documents = json.load(file)

    embedding_model = OpenAIEmbeddings(
        model=os.getenv(
            "OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-small"
        )
    )

    texts = [
        f"{doc['topic']}: {doc['content']}"
        for doc in documents
    ]

    vectors = embedding_model.embed_documents(texts)

    vectors = np.array(vectors, dtype=float)

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    vectors = vectors / np.maximum(norms, 1e-12)

    return documents, vectors, embedding_model


def retrieve_knowledge(
    question: str,
    top_k: int = 3
) -> list[dict]:

    documents, vectors, embedding_model = (
        initialize_knowledge_base()
    )

    query_vector = np.array(
        embedding_model.embed_query(question),
        dtype=float
    )

    query_vector = query_vector / max(
        np.linalg.norm(query_vector),
        1e-12
    )

    similarities = vectors @ query_vector

    top_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "topic": documents[index]["topic"],
            "content": documents[index]["content"],
            "similarity": float(similarities[index])
        })

    return results


def format_knowledge(results: list[dict]) -> str:

    return "\n\n".join(
        f"Topic: {item['topic']}\n"
        f"Guideline: {item['content']}"
        for item in results
    )