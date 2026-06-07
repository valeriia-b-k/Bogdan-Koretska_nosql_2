import os
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"

INPUT_PARQUET = "data/arxiv_subset.parquet"

TOP_K = 5
CANDIDATE_K = 50
RRF_K_DEFAULT = 60


def tokenize(text: str) -> list[str]:
    """
    Проста токенізація для BM25:
    - переводимо текст у нижній регістр;
    - залишаємо слова, цифри і технічні токени;
    - прибираємо зайві символи.
    """
    text = text.lower()
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)?", text)


def build_document_text(row: pd.Series) -> str:
    """
    BM25 будуємо за title + abstract + authors.
    Authors додаємо спеціально, бо один із запитів містить ім'я автора.
    """
    return (
        str(row["title"])
        + " "
        + str(row["abstract"])
        + " "
        + str(row["authors"])
    )


def print_results(title: str, results: list[dict], score_name: str) -> None:
    """
    Красиво друкує результати пошуку.
    """
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    for rank, item in enumerate(results, start=1):
        print(f"\n#{rank}")
        print(f"ID: {item['pinecone_id']}")
        print(f"{score_name}: {item['score']:.4f}")
        print(f"Title: {item['title']}")
        print(f"Authors: {item['authors']}")
        print(f"Category: {item['category']}")
        print(f"Year: {item['year']}")
        print(f"Abstract: {item['abstract'][:350]}...")


def bm25_search(
    query: str,
    df: pd.DataFrame,
    bm25: BM25Okapi,
    top_k: int = TOP_K,
    candidate_k: int = CANDIDATE_K,
) -> list[dict]:
    """
    Лексичний пошук BM25.
    Добре працює для точних термінів, абревіатур і імен.
    """
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    top_indices = np.argsort(scores)[::-1][:candidate_k]

    results = []

    for idx in top_indices[:top_k]:
        row = df.iloc[idx]

        results.append(
            {
                "doc_idx": int(idx),
                "pinecone_id": f"paper_{idx}",
                "score": float(scores[idx]),
                "title": str(row["title"]),
                "abstract": str(row["abstract"]),
                "authors": str(row["authors"]),
                "year": int(row["year"]),
                "category": str(row["category"]),
            }
        )

    return results


def bm25_ranking(
    query: str,
    bm25: BM25Okapi,
    candidate_k: int = CANDIDATE_K,
) -> list[str]:
    """
    Повертає ranking document IDs для RRF.
    """
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:candidate_k]

    return [f"paper_{int(idx)}" for idx in top_indices]


def vector_search(
    query: str,
    model: SentenceTransformer,
    index,
    top_k: int = TOP_K,
    candidate_k: int = CANDIDATE_K,
) -> list[dict]:
    """
    Семантичний пошук через Pinecone.
    Добре працює для перефразувань і змістових запитів.
    """
    query_vector = model.encode(
        query,
        normalize_embeddings=True,
    )

    response = index.query(
        vector=query_vector.tolist(),
        top_k=candidate_k,
        include_metadata=True,
    )

    results = []

    for match in response.matches[:top_k]:
        metadata = match.metadata or {}

        results.append(
            {
                "doc_idx": int(str(match.id).replace("paper_", "")),
                "pinecone_id": match.id,
                "score": float(match.score),
                "title": str(metadata.get("title", "")),
                "abstract": str(metadata.get("abstract", "")),
                "authors": str(metadata.get("authors", "")),
                "year": int(metadata.get("year", 0)),
                "category": str(metadata.get("category", "")),
            }
        )

    return results


def vector_ranking(
    query: str,
    model: SentenceTransformer,
    index,
    candidate_k: int = CANDIDATE_K,
) -> list[str]:
    """
    Повертає ranking document IDs із Pinecone для RRF.
    """
    query_vector = model.encode(
        query,
        normalize_embeddings=True,
    )

    response = index.query(
        vector=query_vector.tolist(),
        top_k=candidate_k,
        include_metadata=False,
    )

    return [match.id for match in response.matches]


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = RRF_K_DEFAULT,
) -> list[tuple[str, float]]:
    """
    Reciprocal Rank Fusion.

    Для кожного документа сумуємо внесок з кожного ranking:
    score += 1 / (k + rank)

    rank починаємо з 1, бо перша позиція має бути rank=1.
    """
    scores: dict[str, float] = {}

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    query: str,
    df: pd.DataFrame,
    bm25: BM25Okapi,
    model: SentenceTransformer,
    index,
    top_k: int = TOP_K,
    candidate_k: int = CANDIDATE_K,
    rrf_k: int = RRF_K_DEFAULT,
) -> list[dict]:
    """
    Гібридний пошук:
    1. беремо ranking BM25;
    2. беремо ranking Pinecone;
    3. об'єднуємо через RRF.
    """
    bm25_ranked_ids = bm25_ranking(query, bm25, candidate_k=candidate_k)
    vector_ranked_ids = vector_ranking(query, model, index, candidate_k=candidate_k)

    fused = reciprocal_rank_fusion(
        rankings=[bm25_ranked_ids, vector_ranked_ids],
        k=rrf_k,
    )

    results = []

    for doc_id, rrf_score in fused[:top_k]:
        idx = int(doc_id.replace("paper_", ""))
        row = df.iloc[idx]

        results.append(
            {
                "doc_idx": idx,
                "pinecone_id": doc_id,
                "score": float(rrf_score),
                "title": str(row["title"]),
                "abstract": str(row["abstract"]),
                "authors": str(row["authors"]),
                "year": int(row["year"]),
                "category": str(row["category"]),
            }
        )

    return results


def compare_rrf_k(
    query: str,
    df: pd.DataFrame,
    bm25: BM25Okapi,
    model: SentenceTransformer,
    index,
) -> None:
    """
    Показує, як змінюється RRF при k=60 і k=1.
    """
    results_k60 = hybrid_search(
        query=query,
        df=df,
        bm25=bm25,
        model=model,
        index=index,
        top_k=TOP_K,
        rrf_k=60,
    )

    results_k1 = hybrid_search(
        query=query,
        df=df,
        bm25=bm25,
        model=model,
        index=index,
        top_k=TOP_K,
        rrf_k=1,
    )

    print("\n" + "=" * 100)
    print(f"RRF k comparison for query: {query}")
    print("=" * 100)

    print("\nRRF with k=60:")
    for rank, item in enumerate(results_k60, start=1):
        print(f"{rank}. [{item['score']:.4f}] {item['title']}")

    print("\nRRF with k=1:")
    for rank, item in enumerate(results_k1, start=1):
        print(f"{rank}. [{item['score']:.4f}] {item['title']}")


def main() -> None:
    print("Loading dataset...")
    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    print(f"Loaded rows: {len(df)}")

    print("Building BM25 corpus...")
    corpus = [build_document_text(row) for _, row in df.iterrows()]
    tokenized_corpus = [tokenize(doc) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    print("BM25 index is ready.")

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)

    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text",
    ]

    for query in queries:
        print("\n\n" + "#" * 100)
        print(f"QUERY: {query}")
        print("#" * 100)

        bm25_results = bm25_search(query, df, bm25)
        vector_results = vector_search(query, model, index)
        hybrid_results = hybrid_search(query, df, bm25, model, index)

        print_results(
            title="Top-5 BM25 results",
            results=bm25_results,
            score_name="BM25 score",
        )

        print_results(
            title="Top-5 Vector search results",
            results=vector_results,
            score_name="Vector score",
        )

        print_results(
            title="Top-5 Hybrid RRF results",
            results=hybrid_results,
            score_name="RRF score",
        )

    compare_rrf_k(
        query="BERT fine-tuning",
        df=df,
        bm25=bm25,
        model=model,
        index=index,
    )


if __name__ == "__main__":
    main()