import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize as l2_normalize
from scipy.sparse import csr_matrix
import numpy as np
import re

embeddings = l2_normalize(np.load("data/embeddings_30k.npy"))
W_EMB = 0.1
W_SHELF = 0.3
W_LIKE = 0.6
W_POP = 0.2

NOISE = {
    # biçim
    "ebook", "ebooks", "e-book", "e-books", "kindle", "kindle-books",
    "nook", "calibre", "paperback", "audio", "audible",
    "audiobook", "audiobooks", "audio-book", "audio-books","séries",

    # sahiplik
    "owned", "books-i-own", "owned-books", "i-own", "own-it", "have",
    "my-books", "my-library", "library", "borrowed","home-library",
    "to-buy", "need-to-buy", "wish-list","on-my-shelf", "my-shelf", "my-book-shelf", "my-bookcase", "my-bookcase","bookshelf",
    "owned","owned-tbr","books-i-own","books-i-own-tbr","books-i-own-to-read","books-i-own-to-buy","books-i-own-to-reread","books-i-own-to-re-read","books-i-own-to-re-read-tbr",
    "books-owned","in-my-library","own-read","own-to-read","own-to-buy","own-to-reread","own-to-re-read","own-to-re-read-tbr","owned-bookshelf","owned-book-shelf","owned-bookcase","owned-bookcase-tbr",
    "own-a-copy","my-collection","my-collection-tbr","my-collection-to-read","my-collection-to-buy","my-collection-to-reread","my-collection-to-re-read","my-collection-to-re-read-tbr",
    # okuma durumu
    "to-read", "currently-reading", "tbr", "maybe", "re-read","re-reads","to-reread", "to-re-read", "currently-reading", "currently-reading-list",
    "dnf", "did-not-finish", "abandoned", "reviewed","re-reading", "reread", "rereading","to-re-read","book-club","book-shelf",
    "personal-library", "personal-collection", "personal-bookshelf", "personal-shelf", "my-bookshelf","unfinished","on-hold","rereads",
    "couldn-t-finish",
    
    # beğeni
    "favorites", "favourites", "favorite", "favorite-series","favourite","shelfari-favorites",
    "4-stars", "5-stars","childhood-favorites", "childhood-favourite", "childhood-favourites",
    "my-favorites","faves","recommendations","favs","favourite-books","favorite-books","favorite-book","favourite-book","all-time-favorites","all-time-favourites","all-time-favorite","all-time-favourite","favorite-series","favourite-series","favorite-series-books","favourite-series-books",

    # içerik hakkında bir şey söylemeyenler
    "default", "books", "novels", "fiction", "series",
    "part-of-a-series", "first-in-series","novel","english","dropped","british",
    
    "1001-books-to-read-before-you-die", "1001-books", "1001-books-to-read","1001"
}


SYNONYMS = {
    # çocuk
    "kids": "children", "kids-books": "children",
    "childrens": "children", "childrens-books": "children",
    "children-s": "children", "children-s-books": "children",
    "children-s-lit": "children", "children-s-literature": "children",
    "childhood-books": "children", "juvenile": "children",
    "childhood": "children",

    # genç
    "ya": "young-adult", "ya-fiction": "young-adult",
    "ya-fantasy": "young-adult", "teen": "young-adult", "youth": "young-adult",
    "young-adult-fiction": "young-adult", "young-adult-fantasy": "young-adult",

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
    "sci-fi-and-fantasy": "sci-fi-fantasy", "fantasy-fiction": "fantasy",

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
    numbers = re.findall(r"(?:#|\bvol(?:ume)?\.?\s*)(\d+)", title, re.IGNORECASE)
    return any(int(num) > 1 for num in numbers)

def normalize(x):
    if x.max() == x.min():
        return x * 0
    return ((x - x.min()) / (x.max() - x.min()))


def match_label(score):
    if score >= 0.65:
        return "Very strong match"
    elif score >= 0.5:
        return "Strong match"
    elif score >= 0.25:
        return "Worth a look"
    else:
        return "none"

def score_book(idx):
    
    emb, shelf, like = score_parts(idx)
    return W_EMB * emb + W_SHELF * shelf + W_LIKE * like

def score_parts(idx):
    
    scores = (matrix @ matrix[idx].T).toarray().ravel()
    emb_scores = embeddings @ embeddings[idx]
    like_scores = (like_matrix @ like_matrix[idx].T).toarray().ravel()
    like_scores = like_scores / like_penalty
        
    scores[idx] = 0
    emb_scores[idx] = 0
    like_scores[idx] = 0
    
    return normalize(emb_scores), normalize(scores), normalize(like_scores)
        

df = pd.read_parquet("data/books_30k.parquet")
df["shelf_text"] = df["popular_shelves"].apply(clean_shelves)

popularity = normalize(np.log1p(df["rating_count"].to_numpy()))

vectorizer = TfidfVectorizer(token_pattern=r"\S+",min_df=50)
matrix = vectorizer.fit_transform(df['shelf_text'])
shelf_names = vectorizer.get_feature_names_out()


likes = pd.read_parquet("data/likes_30k.parquet")

like_matrix = l2_normalize(csr_matrix(
    (np.ones(len(likes), dtype="float32"), (likes["book"], likes["user"])),
    shape=(len(df), likes["user"].max() + 1),
))

like_counts = np.bincount(likes["book"], minlength=len(df))
like_penalty = like_counts ** 0      

def search_titles(query):
    matches = df[df["title"].str.contains(query, case=False,regex=False)]
    matches = matches.assign(
        exact=matches["title"].str.lower() == query.lower(),
        sequel=[is_sequel(title) for title in matches["title"]],
    )
    return matches.sort_values(
        ["exact","sequel","rating_count"], ascending=[False, True, False]
    )

def find_books(queries):
    idxs = []
    not_found = []
    for query in queries:
        
        query = query.strip()
        
        if len(query) < 2:
            continue
        
        matches = search_titles(query)
        
        if matches.empty:
            not_found.append(query)
            continue
        
        idx = matches.index[0]
        
        if idx not in idxs:
            idxs.append(idx)
            
    return idxs, not_found


def recommend(queries, n=10, explore=W_POP):
    
    
    idxs, not_found = find_books(queries)
    if not idxs:
        return {"selected": [], "results": [],"not_found": not_found}

    all_scores = [score_book(idx) for idx in idxs]
    final_scores = np.mean(all_scores, axis=0)
    rank_scores = final_scores - explore * popularity
    
    seen = set()
    for idx in idxs:
        seen.update(df.loc[idx, 'author'])
    
    results = []
        

    for i in rank_scores.argsort()[::-1]:
        authors = set(df.loc[i, 'author'])
        if i in idxs or authors & seen or is_sequel(df.loc[i, 'title']) or not authors:
            continue
        results.append(i)
        seen.update(authors)
        if len(results) >= n:
            break
        
        
    output = []


    for i in results:
        contrib = sum(matrix[idx].multiply(matrix[i]) for idx in idxs).toarray().flatten()
        best = contrib.argsort()[::-1][:5]
        
        output.append({
            "title": df.loc[i, 'title'],
            "authors": ", ".join(df.loc[i, "author_names"]),
            "image": df.loc[i, "image_url"],
            "score": round(float(final_scores[i]),2),
            "shelves": [shelf_names[j] for j in best],
            "label": match_label(final_scores[i])
        })
        
        
    return {
        "selected": df.loc[idxs, 'title'].tolist(),
        "results": output,
        "not_found": not_found
    }
    
    
if __name__ == "__main__":
    data = recommend(["hobbit"])
    print(data["selected"])
    for book in data["results"]:
        print(book["title"], book["score"], book["shelves"])
