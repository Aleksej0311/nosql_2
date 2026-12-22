from pathlib import Path
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "arxiv_subset.parquet"
EMBEDDINGS_FILE = BASE_DIR / "embeddings" / "embeddings.npy"

INDEX_NAME = "arxiv-papers"
DIMENSION = 768
BATCH_SIZE = 200


def main():
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError(
            "PINECONE_API_KEY not found. Check the .env file."
        )

    print("Connecting to Pinecone...")

    pc = Pinecone(api_key=api_key)


    existing_indexes = pc.list_indexes().names()

    if INDEX_NAME not in existing_indexes:
        print("Creating index...")

        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    index = pc.Index(INDEX_NAME)

    print("The index is ready.")


    df = pd.read_parquet(DATA_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)

    if len(df) != len(embeddings):
        raise ValueError("The number of articles and embeddings does not match!")

    print(f"Number of articles to upload: {len(df)}")

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Uploading"):
        end = min(start + BATCH_SIZE, len(df))

        vectors = []

        for i in range(start, end):
            row = df.iloc[i]

            metadata = {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"])[:500],
                "abstract": str(row["abstract"])[:500],
                "authors": str(row["authors"])[:200],
                "year": int(row["year"]),
                "category": str(row["category"])
            }

            vectors.append({
                "id": f"paper_{i}",
                "values": embeddings[i].tolist(),
                "metadata": metadata
            })

        index.upsert(vectors=vectors)

    print("\nChecking index...")

    stats = index.describe_index_stats()

    print("Number of vectors in Pinecone:", stats.total_vector_count)
    print("Upload completed!")


if __name__ == "__main__":
    main()