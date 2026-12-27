import pandas as pd
from collections import Counter

df = pd.read_parquet("data/fantasy_books_10k.parquet")

shelf_counts = Counter()
for shelves in df["popular_shelves"]:
    for shelf in shelves:
        shelf_counts[shelf["name"]] += 1
 
        
for name, n in shelf_counts.most_common(100):
    print(name, n)