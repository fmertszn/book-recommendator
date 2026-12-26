import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_parquet("data/fantasy_books_10k.parquet")
likes = pd.read_parquet("data/likes.parquet")

like_matrix = csr_matrix(
    (np.ones(len(likes)), (likes["book"], likes["user"])),
    shape=(len(df), likes["user"].max() + 1 ),
)

idx = 2

print("Seçilen: ", df.loc[idx, "title"])

scores = cosine_similarity(like_matrix[idx], like_matrix).flatten()
top = scores.argsort()[::-1][1:11]

for i in top:
    print(round(scores[i], 2), df.loc[i, "title"])