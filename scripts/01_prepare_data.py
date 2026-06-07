import json
import os

import pandas as pd
from tqdm import tqdm


INPUT_FILE = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"

TARGET_OLD = 3_000
TARGET_RECENT = 7_000
OLD_YEAR_MAX = 2015
RECENT_YEAR_MIN = 2019

os.makedirs("data", exist_ok=True)


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті.
    update_date може бути датою оновлення, а не першої публікації.
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass

    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список авторів.
    Якщо його немає, беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])

    if parsed:
        parts = []
        for entry in parsed[:10]:
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""

            if last:
                parts.append(f"{last} {first}".strip())

        return ", ".join(parts)

    return paper.get("authors", "").replace("\n", " ").strip()


def build_record(paper: dict) -> dict | None:
    title = paper.get("title", "").replace("\n", " ").strip()
    abstract = paper.get("abstract", "").replace("\n", " ").strip()

    if not title or not abstract:
        return None

    categories_raw = paper.get("categories", "unknown")
    primary_category = categories_raw.split()[0]

    return {
        "id": paper["id"],
        "title": title,
        "abstract": abstract,
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": primary_category,
    }


old_records = []
recent_records = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Reading arXiv dataset"):
        if len(old_records) >= TARGET_OLD and len(recent_records) >= TARGET_RECENT:
            break

        line = line.strip()
        if not line:
            continue

        paper = json.loads(line)
        record = build_record(paper)

        if record is None:
            continue

        year = record["year"]

        if year <= OLD_YEAR_MAX and len(old_records) < TARGET_OLD:
            old_records.append(record)

        elif year >= RECENT_YEAR_MIN and len(recent_records) < TARGET_RECENT:
            recent_records.append(record)


records = old_records + recent_records
df = pd.DataFrame(records)

print(f"\nLoaded papers: {len(df)}")
print(f"Old papers: {len(old_records)}")
print(f"Recent papers: {len(recent_records)}")

print("\nTop-10 categories:")
print(df["category"].value_counts().head(10))

print("\nYear distribution:")
print(df["year"].value_counts().sort_index())

print("\nExample record:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)

print(f"\nSaved to: {OUTPUT_FILE}")