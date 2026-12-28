import gzip
import json
import pandas as pd

ENGLISH = {"eng", "en-US", "en-GB", "en-CA"}
MIN_RATINGS = 2000
TOP_N = 30_000


names = {}
with gzip.open('data/goodreads_book_authors.json.gz', 'rt', encoding="utf-8") as f:
    for line in f:
        author = json.loads(line)
        names[author["author_id"]] = author["name"]
        
def is_english(book):
    language = book["language_code"]
    if language == "":
        return " the " in book["description"].lower()
    return language in ENGLISH


selected = []
with gzip.open("data/goodreads_books.json.gz", "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % 200_000 == 0:
            print(i, "kitap okundu,", len(selected), "seçildi")
        
        
        book = json.loads(line)
        rating_count = int(book["ratings_count"] or 0)
        
        if rating_count < MIN_RATINGS or not book["work_id"]:
            continue
        if not book["description"] or not is_english(book):
            continue
        
        authors = [a["author_id"] for a in book["authors"] if a["role"] == ""]
        if not authors:
            authors = [a["author_id"] for a in book["authors"][:1]]
            
        
        selected.append({
            "title": book["title"],
            "author": authors,
            "author_names": [names.get(a, "") for a in authors],
            "book_id": book["book_id"],
            "work_id": book["work_id"],
            "description": book["description"],
            "popular_shelves": book["popular_shelves"],
            "rating_count": rating_count,
            "average_rating": float(book["average_rating"] or 0),
        })

df = pd.DataFrame(selected)
df = df.sort_values("rating_count", ascending=False)
df = df.drop_duplicates(subset=["work_id"], keep="first").head(TOP_N)
df.to_parquet("data/books_30k.parquet", index=False)

print(df.shape, "| en az puan:", df["rating_count"].min())
print(df[["title", "author_names"]].head(10))
print(df.loc[df["title"].str.contains("Naruto"), "title"].head(10))