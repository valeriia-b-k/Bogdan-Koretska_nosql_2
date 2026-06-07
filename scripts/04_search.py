import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

print(f"Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

print("Loading local dataset...")
df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)

print("Loading local embeddings...")
embeddings = np.load(INPUT_EMBEDDINGS)


def encode_query(query: str) -> np.ndarray:
    """
    Кодує текстовий запит у нормалізований embedding.
    """
    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
    )

    return np.asarray(query_embedding, dtype=np.float32)


def print_pinecone_results(title: str, results) -> None:
    """
    Красиво виводить результати Pinecone.
    """
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    for rank, match in enumerate(results.matches, start=1):
        metadata = match.metadata or {}

        print(f"\n#{rank}")
        print(f"ID: {match.id}")
        print(f"Score: {match.score:.4f}")
        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Category: {metadata.get('category', 'N/A')}")
        print(f"Year: {metadata.get('year', 'N/A')}")
        print(f"Abstract: {metadata.get('abstract', '')[:300]}...")


def semantic_search(query: str, top_k: int = TOP_K) -> None:
    """
    Чистий семантичний пошук без фільтрів.
    """
    query_vector = encode_query(query)

    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True,
    )

    print_pinecone_results(
        title=f"Semantic search query: {query}",
        results=results,
    )


def filtered_search_recent_cs_lg(query: str, top_k: int = TOP_K) -> None:
    """
    Пошук із фільтрацією:
    категорія cs.LG і новіші статті.
    
    У нашій підмножині recent-частина зараз за 2019 рік,
    тому ставимо year >= 2019, а не останні 5 календарних років.
    Ідея така сама: показати пошук із фільтром за роком і категорією.
    """
    query_vector = encode_query(query)

    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True,
        filter={
            "$and": [
                {"category": {"$eq": "cs.LG"}},
                {"year": {"$gte": 2019}},
            ]
        },
    )

    print_pinecone_results(
        title=f"Filtered search A: cs.LG and year >= 2019 | query: {query}",
        results=results,
    )


def filtered_search_old(query: str, top_k: int = TOP_K) -> None:
    """
    Пошук старіших статей: до 2015 року.
    """
    query_vector = encode_query(query)

    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True,
        filter={
            "year": {"$lt": 2015}
        },
    )

    print_pinecone_results(
        title=f"Filtered search B: year < 2015 | query: {query}",
        results=results,
    )


def print_local_metric_results(metric_name: str, scores: np.ndarray, higher_is_better: bool) -> None:
    """
    Виводить топ-5 локальних результатів для конкретної метрики.
    """
    if higher_is_better:
        top_indices = np.argsort(scores)[::-1][:TOP_K]
    else:
        top_indices = np.argsort(scores)[:TOP_K]

    print("\n" + "=" * 90)
    print(f"Local metric comparison: {metric_name}")
    print("=" * 90)

    for rank, idx in enumerate(top_indices, start=1):
        row = df.iloc[idx]
        score = scores[idx]

        print(f"\n#{rank}")
        print(f"paper_{idx}")
        print(f"Score: {score:.4f}")
        print(f"Title: {row['title']}")
        print(f"Category: {row['category']}")
        print(f"Year: {row['year']}")
        print(f"Abstract: {str(row['abstract'])[:300]}...")


def compare_local_metrics(query: str) -> None:
    """
    Порівнює cosine similarity, dot product і L2-distance локально.
    Оскільки ембеддинги нормалізовані, cosine і dot product мають збігатися.
    """
    query_vector = encode_query(query)

    # embeddings і query_vector нормалізовані, тому dot product = cosine similarity
    dot_scores = embeddings @ query_vector

    # Для нормалізованих векторів це також cosine similarity
    cosine_scores = dot_scores.copy()

    # L2-distance: менше значення означає більшу близькість
    l2_distances = np.linalg.norm(embeddings - query_vector, axis=1)

    print_local_metric_results(
        metric_name="Cosine similarity",
        scores=cosine_scores,
        higher_is_better=True,
    )

    print_local_metric_results(
        metric_name="Dot product",
        scores=dot_scores,
        higher_is_better=True,
    )

    print_local_metric_results(
        metric_name="L2 distance",
        scores=l2_distances,
        higher_is_better=False,
    )


def main() -> None:
    print(f"Dataset rows: {len(df)}")
    print(f"Embeddings shape: {embeddings.shape}")

    semantic_query = "teaching machines to recognize objects in pictures"
    filtered_recent_query = "reinforcement learning"
    filtered_old_query = "quantum field theory"
    metric_query = "machine learning for image recognition"

    semantic_search(semantic_query)
    filtered_search_recent_cs_lg(filtered_recent_query)
    filtered_search_old(filtered_old_query)
    compare_local_metrics(metric_query)


if __name__ == "__main__":
    main()