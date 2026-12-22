import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import random


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = BASE_DIR / "data" / "arxiv_subset.parquet"

MAX_RECORDS = 10_000


def extract_year(paper: dict) -> int:
    
    try:
        versions = paper.get("versions", [])

        if versions:
            created = versions[0].get("created", "")
            return int(created.split()[3])

    except (IndexError, ValueError, KeyError, TypeError):
        pass

    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:

    parsed = paper.get("authors_parsed", [])

    if parsed:
        authors = []

        for entry in parsed[:10]:
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""

            if last:
                authors.append(f"{last} {first}".strip())

        return ", ".join(authors)

    return paper.get("authors", "").replace("\n", " ")



def main():

    print("=" * 60)
    print("PREPARING THE DATASET ARXIV")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    records = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in tqdm(file, desc="Processing articles"):

            line = line.strip()
            if not line:
                continue

            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                continue

            title = paper.get("title", "").strip()
            abstract = paper.get("abstract", "").strip()

            if not title or not abstract:
                continue

            categories = paper.get("categories", "unknown").split()
            category = categories[0] if categories else "unknown"

            record = {
                "id": paper.get("id", ""),
                "title": title.replace("\n", " ").strip(),
                "abstract": abstract.replace("\n", " ").strip(),
                "authors": format_authors(paper),
                "year": extract_year(paper),
                "category": category
            }

            if len(records) < MAX_RECORDS:
                records.append(record)
            else:
                index = random.randint(0, len(records))
                if index < MAX_RECORDS:
                    records[index] = record

    if not records:
        raise ValueError("Failed to retrieve records from the dataset.")

    df = pd.DataFrame(records)

    df.to_parquet(OUTPUT_FILE, index=False)

    print("\nNumber of articles:", len(df))
    print("\nDistribution by years:")
    print(df["year"].value_counts().sort_index())

    print("\nTop-10 categories:")
    print(df["category"].value_counts().head(10))

    print("\nExample record:")
    print(df.iloc[0].to_dict())

    print("\nSaved:", OUTPUT_FILE)
    print("\nPREPARATION OF THE DATASET COMPLETED!")


if __name__ == "__main__":
    main()