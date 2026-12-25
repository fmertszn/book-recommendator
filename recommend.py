import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

embeddings = np.load("data/embeddings.npy")
W_EMB = 0.5

NOISE = {
    # biçim
    "ebook", "ebooks", "e-book", "e-books", "kindle", "kindle-books",
    "nook", "calibre", "paperback", "audio", "audible",
    "audiobook", "audiobooks", "audio-book", "audio-books","séries",

    # sahiplik
    "owned", "books-i-own", "owned-books", "i-own", "own-it", "have",
    "my-books", "my-library", "library", "borrowed",
    "to-buy", "need-to-buy", "wish-list","on-my-shelf", "my-shelf", "my-book-shelf", "my-bookcase", "my-bookcase","bookshelf",
    "owned","owned-tbr","books-i-own","books-i-own-tbr","books-i-own-to-read","books-i-own-to-buy","books-i-own-to-reread","books-i-own-to-re-read","books-i-own-to-re-read-tbr",
    "books-owned","in-my-library","own-read","own-to-read","own-to-buy","own-to-reread","own-to-re-read","own-to-re-read-tbr","owned-bookshelf","owned-book-shelf","owned-bookcase","owned-bookcase-tbr",
    "own-a-copy","my-collection","my-collection-tbr","my-collection-to-read","my-collection-to-buy","my-collection-to-reread","my-collection-to-re-read","my-collection-to-re-read-tbr",
    # okuma durumu
    "to-read", "currently-reading", "tbr", "maybe", "re-read","re-reads","to-reread", "to-re-read", "currently-reading", "currently-reading-list",
    "dnf", "did-not-finish", "abandoned", "reviewed","re-reading", "reread", "rereading","to-re-read","book-club","book-shelf",
    "personal-library", "personal-collection", "personal-bookshelf", "personal-shelf", "my-bookshelf","unfinished","on-hold",

    # beğeni
    "favorites", "favourites", "favorite", "favorite-series","favourite",
    "4-stars", "5-stars","childhood-favorites", "childhood-favourite", "childhood-favourites",
    "my-favorites","faves","recommendations","favs","favourite-books","favorite-books","favorite-book","favourite-book",

    # içerik hakkında bir şey söylemeyenler
    "default", "books", "novels", "fiction", "series",
    "part-of-a-series", "first-in-series",
    
    "1001-books-to-read-before-you-die", "1001-books", "1001-books-to-read","1001"
}


SYNONYMS = {
    # çocuk
    "kids": "children", "kids-books": "children",
    "childrens": "children", "childrens-books": "children",
    "children-s": "children", "children-s-books": "children",
    "children-s-lit": "children", "children-s-literature": "children",
    "childhood-books": "children", "juvenile": "children",

    # genç
    "ya": "young-adult", "ya-fiction": "young-adult",
    "ya-fantasy": "young-adult", "teen": "young-adult", "youth": "young-adult",

    # yetişkin
    "adult-fiction": "adult",

    # bilim kurgu
    "sci-fi": "science-fiction", "scifi": "science-fiction",
    "fantascienza": "science-fiction",

    # bilim kurgu + fantastik karışık raflar
    "fantasy-sci-fi": "sci-fi-fantasy", "scifi-fantasy": "sci-fi-fantasy",
    "fantasy-scifi": "sci-fi-fantasy", "sff": "sci-fi-fantasy",
    "science-fiction-fantasy": "sci-fi-fantasy",
    "fantasy-science-fiction": "sci-fi-fantasy",
    "science-fiction-and-fantasy": "sci-fi-fantasy",

    # fantastik
    "fantasía": "fantasy", "fiction-fantasy": "fantasy",

    # paranormal
    "pnr": "paranormal-romance",
    "fantasy-paranormal": "paranormal-fantasy",

    # yaratıklar
    "vampire": "vampires", "shapeshifters": "shifters",
    "witch": "witches", "wizard": "wizards", "dragon": "dragons",

    # mizah
    "humour": "humor", "humorous": "humor",
    "funny": "humor", "hilarious": "humor",

    # klasik ve İngiliz edebiyatı
    "classics": "classic", "clàssics": "classic",
    "classic-literature": "classic",
    "british-literature": "british",
}


def clean_shelves(shelves):
    names = []
    for shelf in shelves:
        name = shelf["name"]
        if name not in NOISE and not name.startswith("read-") and not name.startswith(("read-", "to-read-", "own-", "owned", "books-i-own", "my-")):
            name = SYNONYMS.get(name, name)
            if name not in names:
                names.append(name)
        
    return " ".join(names)


def is_sequel(title):
    m = re.search(r"#(\d+)", title)
    return m is not None and int(m.group(1)) > 1

def normalize(x):
    return ((x - x.min()) / (x.max() - x.min()))

df = pd.read_parquet("data/fantasy_books_10k.parquet")
df["shelf_text"] = df["popular_shelves"].apply(clean_shelves)


vectorizer = TfidfVectorizer(token_pattern=r"\S+",min_df=50)
matrix = vectorizer.fit_transform(df['shelf_text'])
shelf_names = vectorizer.get_feature_names_out()

def recommend(query, n=10):
    matches = df[df['title'].str.contains(query, case=False, regex=False)]


    if matches.empty:
        return {"selected": None, "results": []}


    idx = matches.index[0]


    scores = cosine_similarity(matrix[idx], matrix).flatten()
    emb_scores = cosine_similarity(embeddings[idx].reshape(1, -1), embeddings).flatten()


    scores[idx] = 0
    emb_scores[idx] = 0


    seen = set(df.loc[idx, 'author'])
    results = []


    final_scores = W_EMB * normalize(emb_scores) + (1 - W_EMB) * normalize(scores)


    for i in final_scores.argsort()[::-1]:
        authors = set(df.loc[i, 'author'])
        if i == idx or authors & seen or is_sequel(df.loc[i, 'title']) or not authors:
            continue
        results.append(i)
        seen.update(authors)
        if len(results) >= n:
            break
        
        
    output = []


    for i in results:
        contrib = matrix[idx].multiply(matrix[i]).toarray().flatten()
        best = contrib.argsort()[::-1][:5]
        
        output.append({
            "title": df.loc[i, 'title'],
            "score": round(float(final_scores[i]),2),
            "shelves": [shelf_names[j] for j in best],
        })
        
        
    return {
        "selected": df.loc[idx, 'title'],
        "results": output
    }
    
    
if __name__ == "__main__":
    for book in recommend("The Hobbit")["results"]:
        print(book["title"], book["score"], book["shelves"])