import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import recommend as rec


likes = pd.read_parquet("data/likes_30k.parquet")


counts = likes["user"].value_counts()
eligible = counts[counts >= 10].index


rng = np.random.default_rng(42)
test_users = rng.choice(eligible, size = 500, replace=False)


test_likes = likes[likes["user"].isin(test_users)]
hidden = test_likes.groupby("user").sample(n=1, random_state=42)


train = likes.drop(hidden.index)


rec.like_matrix = rec.l2_normalize(csr_matrix(
    (np.ones(len(train), dtype="float32"), (train["book"], train["user"])),
    shape=rec.like_matrix.shape,
))
rec.like_penalty = rec.like_counts ** 0


train_test = train[train["user"].isin(test_users)]
exam = hidden
hits = 0


popularity = np.bincount(train["book"], minlength=len(rec.df)).astype(float)
pop_hits = 0

saved = []

for user, hidden_book in zip(exam["user"], exam["book"]):
    liked = train_test.loc[train_test["user"] == user, "book"].to_numpy()
    inputs = rng.choice(liked, size=5, replace=False)
    
    parts = [rec.score_parts(b) for b in inputs]
    emb, shelf, like = np.mean(parts, axis=0)
    saved.append((emb, shelf, like, liked, hidden_book))
        
    pop_scores = popularity.copy()
    pop_scores[liked] = -1
    pop_top10 = pop_scores.argsort()[::-1][:10]
    if hidden_book in pop_top10:
        pop_hits += 1

def evaluate(w_emb, w_shelf, w_like):
    
    hits = 0
    for emb, shelf, like, liked, hidden_book in saved:
        final_scores = w_emb * emb + w_like * like + w_shelf * shelf
        final_scores[liked] = -1
        top10 = final_scores.argsort()[::-1][:10]
    
        if hidden_book in top10:
            hits +=1
    
    return hits / len(saved)

for w in [(0, 0, 1), (0, 0.2, 0.8), (0.1, 0.1, 0.8), (0, 0.4, 0.6), (0.1, 0.3, 0.6), (0.3, 0.3, 0.4)]:
    print(w, evaluate(*w))
print("popülerlik:", pop_hits / len(saved))

