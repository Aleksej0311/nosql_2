from pathlib import Path
import numpy as np
import pandas as pd
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "arxiv_subset.parquet"
OUTPUT_DIR = BASE_DIR / "embeddings"
OUTPUT_FILE = OUTPUT_DIR / "embeddings.npy"

MODEL_NAME = "allenai/specter2_base"
ADAPTER_NAME = "allenai/specter2"

BATCH_SIZE = 64
MAX_LENGTH = 512


def main():
    print("Loading the dataset...")

    df = pd.read_parquet(INPUT_FILE)

    print("Number of articles:", len(df))

    texts = (
        df["title"].fillna("")
        + " [SEP] "
        + df["abstract"].fillna("")
    ).tolist()

    print("\nLoading the tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("\nLoading SPECTER2...")
    model = AutoAdapterModel.from_pretrained(MODEL_NAME)

    print("\nLoading proximity adapter...")
    model.load_adapter(
        ADAPTER_NAME,
        source="hf",
        load_as="proximity",
        set_active=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    print("Device:", device)

    all_embeddings = []

    print("\nCreating embeddings...")

    with torch.no_grad():
        for start in tqdm(
            range(0, len(texts), BATCH_SIZE),
            desc="Processing"
        ):
            batch_texts = texts[start:start + BATCH_SIZE]

            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
                return_token_type_ids=False
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            outputs = model(**inputs)

            embeddings = outputs.last_hidden_state[:, 0, :]

            embeddings = torch.nn.functional.normalize(
                embeddings,
                p=2,
                dim=1
            )

            all_embeddings.append(
                embeddings.cpu().numpy()
            )

    embeddings = np.concatenate(all_embeddings, axis=0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)

    print("\nResults:")
    print("Number of embeddings:", embeddings.shape[0])
    print("Vector dimensionality:", embeddings.shape[1])
    print("Norm of the first vector:", np.linalg.norm(embeddings[0]))

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()