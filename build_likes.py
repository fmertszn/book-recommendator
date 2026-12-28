import gzip
import json
import numpy as np
import pandas as pd

N_USERS = 300_000

print(pd.read_csv("data/goodreads_interactions.csv", nrows=3))
print(pd.read_csv("data/book_id_map.csv", nrows=3))

df = pd.read_parquet("data/books_30k.parquet")
work_to_idx = {work_id: i for i, work_id in enumerate(df["work_id"])}


book_to_idx = {}
with gzip.open("data/goodreads_books.json.gz", "rt", encoding="utf-8") as f:
    for line in f:
        book = json.loads(line)
        if book["work_id"] in work_to_idx:
            book_to_idx[book["book_id"]] = work_to_idx[book["work_id"]]
print(len(book_to_idx), "baskı")


id_map = pd.read_csv("data/book_id_map.csv", dtype={"book_id": str}) 
rows = id_map["book_id"].map(book_to_idx).fillna(-1).astype("int32").to_numpy()
csv_to_idx = np.full(id_map["book_id_csv"].max() + 1, -1, dtype="int32")
csv_to_idx[id_map["book_id_csv"]] = rows

parts = []
reader = pd.read_csv(
    "data/goodreads_interactions.csv",
    usecols=["user_id", "book_id", "rating"],
    dtype="int32",
    chunksize=10_000_000
)
for k, chunk in enumerate(reader):
    chunk = chunk[chunk["rating"] >= 4]
    book = csv_to_idx[chunk["book_id"]]
    part = pd.DataFrame({"user": chunk["user_id"].to_numpy(), "book": book})
    parts.append(part[part["book"] >= 0])
    print((k + 1) * 10, "milyon satır okundu")
    

likes = pd.concat(parts, ignore_index=True).drop_duplicates()

counts = likes["user"].value_counts()
eligible = counts[counts >= 10].index.to_numpy()
rng = np.random.default_rng(42)
chosen = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)
likes = likes[likes["user"].isin(chosen)].copy()


likes["user"] = pd.factorize(likes["user"])[0]
likes.to_parquet("data/likes_30k.parquet", index=False)

print(len(likes), "beğeni |", likes["user"].nunique(), "kullanıcı |", likes["book"].nunique(), "kitap")