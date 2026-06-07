import json
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"

INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 100

PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"

PROGRESS_FILE = "embeddings/pinecone_upload_progress.json"
MAX_RETRIES = 5


def load_progress() -> int:
    if not os.path.exists(PROGRESS_FILE):
        return 0

    with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    return int(data.get("next_start_idx", 0))


def save_progress(next_start_idx: int) -> None:
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump({"next_start_idx": next_start_idx}, f)


def upsert_with_retry(index, vectors: list[dict]) -> None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            index.upsert(vectors=vectors)
            return
        except Exception as e:
            wait_seconds = 5 * attempt
            print(
                f"\nUpsert failed on attempt {attempt}/{MAX_RETRIES}: {type(e).__name__}: {e}"
            )

            if attempt == MAX_RETRIES:
                raise

            print(f"Retrying in {wait_seconds} seconds...")
            time.sleep(wait_seconds)


def main() -> None:
    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY is missing. Check your .env file.")

    print("Initializing Pinecone client...")
    pc = Pinecone(api_key=api_key)

    existing_indexes = pc.list_indexes().names()

    if INDEX_NAME not in existing_indexes:
        print(f"Creating index: {INDEX_NAME}")

        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=PINECONE_CLOUD,
                region=PINECONE_REGION,
            ),
        )

        print("Waiting for index to become ready...")

        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(5)
    else:
        print(f"Index already exists: {INDEX_NAME}")

    index = pc.Index(INDEX_NAME)

    print("Loading dataset...")
    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)

    print("Loading embeddings...")
    embeddings = np.load(INPUT_EMBEDDINGS)

    if len(df) != len(embeddings):
        raise ValueError(
            f"Dataset and embeddings size mismatch: "
            f"{len(df)} rows vs {len(embeddings)} embeddings"
        )

    if embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"expected {VECTOR_DIM}, got {embeddings.shape[1]}"
        )

    print(f"Rows: {len(df)}")
    print(f"Embeddings shape: {embeddings.shape}")

    start_from = load_progress()

    if start_from > 0:
        print(f"Resuming upload from row: {start_from}")
    else:
        print("Starting upload from row 0")

    print("Uploading vectors to Pinecone...")

    for start_idx in tqdm(
        range(start_from, len(df), BATCH_SIZE),
        desc="Upserting batches",
    ):
        end_idx = min(start_idx + BATCH_SIZE, len(df))

        vectors = []

        for i in range(start_idx, end_idx):
            row = df.iloc[i]

            metadata = {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"])[:300],
                "abstract": str(row["abstract"])[:500],
                "authors": str(row["authors"])[:200],
                "year": int(row["year"]),
                "category": str(row["category"]),
            }

            vectors.append(
                {
                    "id": f"paper_{i}",
                    "values": embeddings[i].tolist(),
                    "metadata": metadata,
                }
            )

        upsert_with_retry(index, vectors)
        save_progress(end_idx)

        print(f"Uploaded rows: {end_idx}/{len(df)}")

    print("Upload finished.")

    stats = index.describe_index_stats()
    print("\nIndex stats:")
    print(stats)

    total_vectors = stats.get("total_vector_count", "unknown")
    print(f"\nTotal vectors in index: {total_vectors}")


if __name__ == "__main__":
    main()