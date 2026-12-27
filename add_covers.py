import gzip
import json
import pandas as pd

PATH = "data/fantasy_books_10k.parquet"
df = pd.read_parquet(PATH)
wanted_books = set(df["book_id"])
wanted_works = set(df["work_id"])

own = {}      
other = {}    
best = {}     

with gzip.open("data/goodreads_books_fantasy_paranormal.json.gz", "rt", encoding="utf-8") as f:
    for line in f:
        book = json.loads(line)
        work_id = book["work_id"]
        url = book["image_url"]

        if not work_id or work_id not in wanted_works or not url or "nophoto" in url:
            continue

        if book["book_id"] in wanted_books:
            own[book["book_id"]] = url

        count = int(book["ratings_count"] or 0)
        if count > best.get(work_id, -1):
            best[work_id] = count
            other[work_id] = url

own_covers = df["book_id"].map(own)
other_covers = df["work_id"].map(other)
df["image_url"] = own_covers.fillna(other_covers).fillna("")
df.to_parquet(PATH, index=False)

print("kendi kapağı:", own_covers.notna().sum())
print("başka baskıdan:", (own_covers.isna() & other_covers.notna()).sum())
print("kapaksız:", (df["image_url"] == "").sum())