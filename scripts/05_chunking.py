import os
import re
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer


load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

INPUT_PARQUET = "data/arxiv_subset.parquet"

FIXED_INDEX_NAME = "arxiv-chunks-fixed"
SEMANTIC_INDEX_NAME = "arxiv-chunks-semantic"

PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"

N_LONGEST_ARTICLES = 30
FIXED_CHUNK_SIZE = 80
FIXED_OVERLAP = 20
SEMANTIC_MAX_WORDS = 100

BATCH_SIZE = 32


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)


def create_index_if_needed(index_name: str) -> None:
    """
    Створює Pinecone index, якщо він ще не існує.
    """
    existing_indexes = pc.list_indexes().names()

    if index_name not in existing_indexes:
        print(f"Creating index: {index_name}")

        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=PINECONE_CLOUD,
                region=PINECONE_REGION,
            ),
        )

        print(f"Waiting for index {index_name} to become ready...")

        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(5)
    else:
        print(f"Index already exists: {index_name}")


def fixed_size_chunk(text: str, chunk_size: int = FIXED_CHUNK_SIZE, overlap: int = FIXED_OVERLAP) -> list[str]:
    """
    Fixed-size chunking:
    ріже текст на фрагменти з фіксованою кількістю слів.
    overlap дозволяє частково дублювати контекст між сусідніми чанками.
    """
    words = text.split()

    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

    return chunks


def split_sentences(text: str) -> list[str]:
    """
    Проста сегментація на речення.
    Для навчального завдання достатньо regex-підходу.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def semantic_chunk(text: str, max_words: int = SEMANTIC_MAX_WORDS) -> list[str]:
    """
    Semantic chunking:
    не ріже текст просто кожні N слів, а збирає чанки з цілих речень.
    Це краще зберігає завершені думки.
    """
    sentences = split_sentences(text)

    if not sentences:
        return [text]

    chunks = []
    current_chunk = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence.split())

        if current_chunk and current_len + sentence_len > max_words:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_len = sentence_len
        else:
            current_chunk.append(sentence)
            current_len += sentence_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def prepare_longest_articles() -> pd.DataFrame:
    """
    Вибирає 30 статей із найдовшими abstract.
    """
    df_copy = df.copy()
    df_copy["abstract_word_count"] = df_copy["abstract"].astype(str).apply(lambda x: len(x.split()))

    longest = (
        df_copy
        .sort_values("abstract_word_count", ascending=False)
        .head(N_LONGEST_ARTICLES)
        .reset_index(drop=True)
    )

    print(f"Selected longest articles: {len(longest)}")
    print("Abstract word count statistics:")
    print(longest["abstract_word_count"].describe())

    return longest


def build_chunks(longest_df: pd.DataFrame, strategy: str) -> list[dict]:
    """
    Створює список чанків для fixed або semantic стратегії.
    """
    all_chunks = []

    for article_idx, row in longest_df.iterrows():
        full_text = f"{row['title']} [SEP] {row['abstract']}"

        if strategy == "fixed":
            chunks = fixed_size_chunk(full_text)
        elif strategy == "semantic":
            chunks = semantic_chunk(full_text)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        for chunk_idx, chunk_text in enumerate(chunks):
            all_chunks.append(
                {
                    "id": f"{strategy}_paper_{article_idx}_chunk_{chunk_idx}",
                    "text": chunk_text,
                    "metadata": {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"])[:300],
                        "chunk_text": chunk_text[:500],
                        "chunk_number": int(chunk_idx),
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                    },
                }
            )

    return all_chunks


def upload_chunks(index_name: str, chunks: list[dict]) -> None:
    """
    Кодує чанки і завантажує їх у Pinecone.
    """
    index = pc.Index(index_name)

    print(f"\nUploading {len(chunks)} chunks to {index_name}")

    for start in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"Uploading to {index_name}"):
        end = min(start + BATCH_SIZE, len(chunks))
        batch = chunks[start:end]

        texts = [item["text"] for item in batch]

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        vectors = []

        for item, emb in zip(batch, embeddings):
            vectors.append(
                {
                    "id": item["id"],
                    "values": emb.tolist(),
                    "metadata": item["metadata"],
                }
            )

        index.upsert(vectors=vectors)


def search_chunks(index_name: str, query: str, top_k: int = 5) -> None:
    """
    Виконує пошук по chunk-індексу.
    """
    index = pc.Index(index_name)

    query_vector = model.encode(
        query,
        normalize_embeddings=True,
    )

    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True,
    )

    print("\n" + "=" * 90)
    print(f"Search in {index_name}")
    print(f"Query: {query}")
    print("=" * 90)

    for rank, match in enumerate(results.matches, start=1):
        metadata = match.metadata or {}

        print(f"\n#{rank}")
        print(f"Score: {match.score:.4f}")
        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Category: {metadata.get('category', 'N/A')}")
        print(f"Year: {metadata.get('year', 'N/A')}")
        print(f"Chunk number: {metadata.get('chunk_number', 'N/A')}")
        print(f"Chunk text: {metadata.get('chunk_text', '')[:400]}...")


def main() -> None:
    print("Preparing longest articles...")
    longest_df = prepare_longest_articles()

    fixed_chunks = build_chunks(longest_df, strategy="fixed")
    semantic_chunks = build_chunks(longest_df, strategy="semantic")

    print(f"\nFixed chunks count: {len(fixed_chunks)}")
    print(f"Semantic chunks count: {len(semantic_chunks)}")

    create_index_if_needed(FIXED_INDEX_NAME)
    create_index_if_needed(SEMANTIC_INDEX_NAME)

    upload_chunks(FIXED_INDEX_NAME, fixed_chunks)
    upload_chunks(SEMANTIC_INDEX_NAME, semantic_chunks)

    print("\nIndex stats:")
    print(FIXED_INDEX_NAME, pc.Index(FIXED_INDEX_NAME).describe_index_stats())
    print(SEMANTIC_INDEX_NAME, pc.Index(SEMANTIC_INDEX_NAME).describe_index_stats())

    test_queries = [
        "neural network image classification",
        "quantum field theory and gravity",
        "reinforcement learning decision making",
    ]

    for query in test_queries:
        search_chunks(FIXED_INDEX_NAME, query)
        search_chunks(SEMANTIC_INDEX_NAME, query)


if __name__ == "__main__":
    main()