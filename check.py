import pandas as pd

df = pd.read_parquet("data/fantasy_books_10k.parquet")
print(df.shape)
print(df.iloc[0])