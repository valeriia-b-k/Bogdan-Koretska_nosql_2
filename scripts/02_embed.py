import os
import math

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
TMP_FILE = "embeddings/embeddings_partial.npy"

MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 32


os.makedirs("embeddings", exist_ok=True)


def main() -> None:
    print("Loading dataset...")
    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)

    print(f"Loaded papers: {len(df)}")

    texts = (
        df["title"].astype(str)
        + " [SEP] "
        + df["abstract"].astype(str)
    ).tolist()

    total = len(texts)
    embedding_dim = 768

    if os.path.exists(TMP_FILE):
        print(f"Found partial embeddings: {TMP_FILE}")
        embeddings = np.load(TMP_FILE)
        start_idx = embeddings.shape[0]
        print(f"Resuming from item: {start_idx}/{total}")
    else:
        embeddings = np.empty((0, embedding_dim), dtype=np.float32)
        start_idx = 0
        print("No partial file found. Starting from zero.")

    if start_idx >= total:
        print("All embeddings already computed.")
        np.save(OUTPUT_FILE, embeddings[:total])
        print(f"Saved final embeddings to: {OUTPUT_FILE}")
        return

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    batches_total = math.ceil((total - start_idx) / BATCH_SIZE)
    print(f"Encoding from {start_idx} to {total}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Remaining batches: {batches_total}")

    for batch_start in range(start_idx, total, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total)
        batch_texts = texts[batch_start:batch_end]

        batch_embeddings = model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        batch_embeddings = np.asarray(batch_embeddings, dtype=np.float32)
        embeddings = np.vstack([embeddings, batch_embeddings])

        np.save(TMP_FILE, embeddings)

        done = embeddings.shape[0]
        percent = done / total * 100
        print(f"Saved checkpoint: {done}/{total} ({percent:.2f}%)")

    np.save(OUTPUT_FILE, embeddings)

    print("\nEmbedding statistics:")
    print(f"Texts encoded: {len(texts)}")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Embedding dimension: {embeddings.shape[1]}")

    first_norm = np.linalg.norm(embeddings[0])
    print(f"Norm of first embedding: {first_norm:.4f}")

    print(f"\nSaved final embeddings to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()