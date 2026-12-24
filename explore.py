import gzip
import json
from collections import Counter
import pandas as pd

ENGLISH = {"eng", "en-US", "en-GB"}
selected = []

lang_counts = Counter()

with gzip.open('data/goodreads_books_fantasy_paranormal.json.gz', 'rt', encoding="utf-8") as f:
    for i, line in enumerate(f):
        book = json.loads(line)
        lang_counts[book["language_code"]] += 1
        
        if not book["description"] or book["language_code"] not in ENGLISH:
            continue
        
        selected.append({
            "title": book["title"],
            "author": [a["author_id"] for a in book["authors"] if a["role"] == ""],
            "book_id": book["book_id"],
            "work_id": book["work_id"],
            "description": book["description"],
            "popular_shelves": book["popular_shelves"],
            "similar_books": book["similar_books"],
            "rating_count": int(book["ratings_count"]),
            "average_rating": float(book["average_rating"]),
        })


books_df = pd.DataFrame(selected)
books_df = books_df.sort_values(by="rating_count", ascending=False)
books_df = books_df.drop_duplicates(subset=["work_id"], keep="first")
books_df = books_df.head(10000)
books_df.to_parquet("data/fantasy_books_10k.parquet", index=False)