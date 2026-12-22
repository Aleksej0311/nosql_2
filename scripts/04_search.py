from pathlib import Path
import os
from xml.parsers.expat import model
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from adapters import AutoAdapterModel
from transformers import AutoTokenizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "arxiv_subset.parquet"
EMBEDDINGS_FILE = BASE_DIR / "embeddings" / "embeddings.npy"

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
ADAPTER_NAME = "allenai/specter2"



def load_model():
    print("Loading SPECTER2...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoAdapterModel.from_pretrained(MODEL_NAME)


    proximity_name = model.load_adapter(
        "allenai/specter2",
        source="hf",
        load_as="proximity"
    )


    query_name = model.load_adapter(
        "allenai/specter2_adhoc_query",
        source="hf",
        load_as="adhoc_query"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.set_active_adapters("proximity")

    print("Active document adapter:", model.active_adapters)

    model.to(device)
    model.eval()


    print("Loaded adapters:", model.adapters_config)

    return tokenizer, model, device



def encode_query(query, tokenizer, model, device):


    model.set_active_adapters("adhoc_query")

    print("Active query adapter:", model.active_adapters)

    inputs = tokenizer(
        [query],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
        return_token_type_ids=False
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

        embedding = outputs.last_hidden_state[:, 0, :]

        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

    return embedding.cpu().numpy()[0]


def print_results(matches):
    if not matches:
        print("No matching articles found.")
        return

    for i, match in enumerate(matches, 1):
        metadata = match["metadata"]

        print(f"\n{i}. {metadata.get('title', 'No title')}")
        print("Category:", metadata.get("category"))
        print("Year:", metadata.get("year"))
        print("Abstract:", metadata.get("abstract", "")[:250])
        print("Score:", round(match["score"], 4))


def main():
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY not found in the .env file")

    pc = Pinecone(api_key=api_key)
    index = pc.Index(INDEX_NAME)

    tokenizer, model, device = load_model()

    query = "Deep learning methods for image classification"

    query_vector = encode_query(
        query, tokenizer, model, device
    )


    print("\n===== SEMANTIC SEARCH =====")

    results = index.query(
        vector=query_vector.tolist(),
        top_k=5,
        include_metadata=True
    )

    print_results(results["matches"])


    print("\n===== FILTERED SEARCH =====")

    filter_recent = {
        "year": {"$gte": 2003},
        "category": {"$eq": "cs.LG"}
    }

    filtered = index.query(
        vector=query_vector.tolist(),
        top_k=5,
        filter=filter_recent,
        include_metadata=True
    )

    print("\nArticles in cs.LG from 2003:")
    print_results(filtered["matches"])

    filter_old = {
        "year": {"$lt": 2000}
    }

    old_results = index.query(
        vector=query_vector.tolist(),
        top_k=5,
        filter=filter_old,
        include_metadata=True
    )

    print("\nArticles before 2000:")
    print_results(old_results["matches"])


    print("\n===== COMPARISON OF METRICS =====")

    df = pd.read_parquet(DATA_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)


    cosine_scores = cosine_similarity(
        query_vector.reshape(1, -1),
        embeddings
    )[0]

    cosine_top5 = np.argsort(cosine_scores)[::-1][:5]


    dot_scores = embeddings @ query_vector
    dot_top5 = np.argsort(dot_scores)[::-1][:5]


    l2_distances = np.linalg.norm(
        embeddings - query_vector,
        axis=1
    )

    l2_top5 = np.argsort(l2_distances)[:5]

    print("\nCosine Similarity — Top 5:")
    for i in cosine_top5:
        print(df.iloc[i]["title"], cosine_scores[i])

    print("\nDot Product — Top 5:")
    for i in dot_top5:
        print(df.iloc[i]["title"], dot_scores[i])

    print("\nEuclidean Distance (L2) — Top 5:")
    for i in l2_top5:
        print(df.iloc[i]["title"], l2_distances[i])


if __name__ == "__main__":
    main()