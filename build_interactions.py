import pandas as pd
import gzip
import json

df = pd.read_parquet("data/fantasy_books_10k.parquet")
work_to_idx = {work_id: i for i, work_id in enumerate(df["work_id"])}

book_to_idx = {}

with gzip.open('data/goodreads_books_fantasy_paranormal.json.gz', 'rt', encoding="utf-8") as f:
    for line in f:
        book = json.loads(line)
        work_id = book["work_id"]
        
        if work_id and work_id in work_to_idx:
            book_to_idx[book["book_id"]] = work_to_idx[work_id]
            
user_to_id = {}

users = []
books = []

with gzip.open("data/goodreads_interactions_fantasy_paranormal.json.gz", "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        
        if i % 5_000_000 == 0:
            print(i, ". satır okundu")
        
        records = json.loads(line)
        
        
        if records["rating"] < 4:
            continue
        if records["book_id"] not in book_to_idx:
            continue
        
        user_id = user_to_id.setdefault(records["user_id"], len(user_to_id))
        users.append(user_id)
        books.append(book_to_idx[records["book_id"]])
        

likes = pd.DataFrame({"user": users, "book": books}).drop_duplicates()
print(len(likes), "beğeni", len(user_to_id), "kullanıcı")
likes.to_parquet("data/likes.parquet", index=False)