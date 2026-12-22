from pathlib import Path
import os
import re
import time
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from adapters import AutoAdapterModel
from transformers import AutoTokenizer
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "arxiv_subset.parquet"

MODEL_NAME = "allenai/specter2_base"

PROXIMITY_ADAPTER = "allenai/specter2"
QUERY_ADAPTER = "allenai/specter2_adhoc_query"

DIMENSION = 768

FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"

BATCH_SIZE = 64
UPLOAD_BATCH_SIZE = 100

CHUNK_SIZE = 120
OVERLAP = 30
SEMANTIC_MAX_WORDS = 120

TOP_K = 5


def load_model():

    print("\nLoading SPECTER2...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoAdapterModel.from_pretrained(MODEL_NAME)

    model.load_adapter(
        PROXIMITY_ADAPTER,
        source="hf",
        load_as="proximity"
    )

    model.load_adapter(
        QUERY_ADAPTER,
        source="hf",
        load_as="adhoc_query"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    model.set_active_adapters("proximity")

    print("Device:", device)
    print("Active adapter:", model.active_adapters)

    return tokenizer, model, device



def fixed_size_chunking(text, chunk_size=120, overlap=30):

    words = str(text).split()

    chunks = []

    step = chunk_size - overlap

    if step <= 0:
        raise ValueError("Overlap must be less than chunk size")

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if start + chunk_size >= len(words):
            break

    return chunks



def semantic_chunking(text, max_words=120):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        str(text).strip()
    )

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_words = len(sentence.split())

        if sentence_words > max_words:

            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_word_count = 0

            chunks.extend(
                fixed_size_chunking(
                    sentence,
                    chunk_size=max_words,
                    overlap=0
                )
            )

            continue

        if (
            current_word_count + sentence_words > max_words
            and current_sentences
        ):

            chunks.append(" ".join(current_sentences))

            current_sentences = []
            current_word_count = 0

        current_sentences.append(sentence)
        current_word_count += sentence_words

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks



def prepare_chunks(df):

    fixed_chunks = []
    semantic_chunks = []

    print("\nA selection of 30 articles with the longest abstracts...")

    longest_articles = (
        df.assign(
            abstract_length=df["abstract"].fillna("").str.len()
        )
        .sort_values("abstract_length", ascending=False)
        .head(30)
    )

    print("Selected articles:", len(longest_articles))

    for _, row in longest_articles.iterrows():

        abstract = str(row["abstract"])

        if not abstract.strip():
            continue

        common_metadata = {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"])[:500],
            "year": int(row["year"]),
            "category": str(row["category"])
        }


        chunks = fixed_size_chunking(
            abstract,
            CHUNK_SIZE,
            OVERLAP
        )

        for chunk_number, chunk_text in enumerate(chunks):

            fixed_chunks.append({
                **common_metadata,
                "chunk_number": chunk_number,
                "chunk_text": chunk_text
            })


        chunks = semantic_chunking(
            abstract,
            SEMANTIC_MAX_WORDS
        )

        for chunk_number, chunk_text in enumerate(chunks):

            semantic_chunks.append({
                **common_metadata,
                "chunk_number": chunk_number,
                "chunk_text": chunk_text
            })

    print("\nNumber of Fixed-size chunks:", len(fixed_chunks))
    print("Number of Semantic chunks:", len(semantic_chunks))

    return fixed_chunks, semantic_chunks



def create_index(pc, index_name):

    existing_indexes = pc.list_indexes().names()

    if index_name not in existing_indexes:

        print(f"\nCreating index {index_name}...")

        pc.create_index(
            name=index_name,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )


        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(2)

    print(f"Index {index_name} is ready.")

    return pc.Index(index_name)



def create_embeddings(texts, tokenizer, model, device):

    embeddings_list = []

    model.set_active_adapters("proximity")

    with torch.no_grad():

        for start in tqdm(
            range(0, len(texts), BATCH_SIZE),
            desc="Creating embeddings"
        ):

            batch_texts = texts[start:start + BATCH_SIZE]

            inputs = tokenizer(
                batch_texts,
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

            outputs = model(**inputs)

            vectors = outputs.last_hidden_state[:, 0, :]

            vectors = torch.nn.functional.normalize(
                vectors,
                p=2,
                dim=1
            )

            embeddings_list.append(
                vectors.cpu().numpy()
            )

    return np.concatenate(embeddings_list, axis=0)



def upload_chunks(index, chunks, embeddings, prefix):

    print(f"\nLoading {prefix} chunks into Pinecone...")

    if len(chunks) != len(embeddings):
        raise ValueError("The number of chunks and embeddings does not match")

    for start in tqdm(
        range(0, len(chunks), UPLOAD_BATCH_SIZE),
        desc=f"Upload {prefix}"
    ):

        end = min(start + UPLOAD_BATCH_SIZE, len(chunks))

        vectors = []

        for i in range(start, end):

            chunk = chunks[i]

            safe_id = chunk["arxiv_id"].replace("/", "_")

            vectors.append({
                "id": f"{prefix}_{safe_id}_{chunk['chunk_number']}",
                "values": embeddings[i].tolist(),
                "metadata": {
                    "arxiv_id": chunk["arxiv_id"],
                    "title": chunk["title"],
                    "chunk_text": chunk["chunk_text"],
                    "chunk_number": chunk["chunk_number"],
                    "year": chunk["year"],
                    "category": chunk["category"]
                }
            })

        index.upsert(vectors=vectors)

    stats = index.describe_index_stats()

    print(
        f"The number of vectors in {prefix}:",
        stats.total_vector_count
    )



def search_chunks(
    index,
    query,
    tokenizer,
    model,
    device,
    index_name
):


    model.set_active_adapters("adhoc_query")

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

        query_vector = outputs.last_hidden_state[:, 0, :]

        query_vector = torch.nn.functional.normalize(
            query_vector,
            p=2,
            dim=1
        )

    results = index.query(
        vector=query_vector.cpu().numpy()[0].tolist(),
        top_k=TOP_K,
        include_metadata=True
    )

    print(f"\nIndex: {index_name}")
    print("Query:", query)

    if not results["matches"]:
        print("Results not found.")
        return

    for number, match in enumerate(results["matches"], 1):

        metadata = match["metadata"]

        print(f"\n{number}. {metadata.get('title')}")
        print("arXiv ID:", metadata.get("arxiv_id"))
        print("Year:", metadata.get("year"))
        print("Category:", metadata.get("category"))
        print("Chunk Number:", metadata.get("chunk_number"))
        print("Score:", round(match["score"], 4))

        print(
            "Chunk Text:",
            metadata.get("chunk_text", "")[:300]
        )



def main():

    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise ValueError("PINECONE_API_KEY not found in .env file")

    print("Loading dataset...")

    df = pd.read_parquet(DATA_FILE)

    tokenizer, model, device = load_model()

    fixed_chunks, semantic_chunks = prepare_chunks(df)

    if not fixed_chunks or not semantic_chunks:
        raise ValueError("Failed to create chunks")


    pc = Pinecone(api_key=api_key)

    fixed_index = create_index(pc, FIXED_INDEX)
    semantic_index = create_index(pc, SEMANTIC_INDEX)


    fixed_texts = [
        chunk["chunk_text"]
        for chunk in fixed_chunks
    ]

    print("\n===== FIXED-SIZE EMBEDDINGS =====")

    fixed_embeddings = create_embeddings(
        fixed_texts,
        tokenizer,
        model,
        device
    )

    upload_chunks(
        fixed_index,
        fixed_chunks,
        fixed_embeddings,
        "fixed"
    )


    semantic_texts = [
        chunk["chunk_text"]
        for chunk in semantic_chunks
    ]

    print("\n===== SEMANTIC EMBEDDINGS =====")

    semantic_embeddings = create_embeddings(
        semantic_texts,
        tokenizer,
        model,
        device
    )

    upload_chunks(
        semantic_index,
        semantic_chunks,
        semantic_embeddings,
        "semantic"
    )


    test_queries = [
        "Neural networks and artificial intelligence",
        "Quantum computing and quantum algorithms",
        "Medical image processing and disease detection"
    ]

    print("\n\n===== CHUNK SEARCH COMPARISON =====")

    for query in test_queries:

        print("\n" + "=" * 70)
        print("TEST REQUEST:", query)
        print("=" * 70)

        search_chunks(
            fixed_index,
            query,
            tokenizer,
            model,
            device,
            FIXED_INDEX
        )

        search_chunks(
            semantic_index,
            query,
            tokenizer,
            model,
            device,
            SEMANTIC_INDEX
        )

    print("\n===== CHUNKING COMPLETED =====")


if __name__ == "__main__":
    main()