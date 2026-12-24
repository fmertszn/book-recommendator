import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re


NOISE = {
    # biçim
    "ebook", "ebooks", "e-book", "e-books", "kindle", "kindle-books",
    "nook", "calibre", "paperback", "audio", "audible",
    "audiobook", "audiobooks", "audio-book", "audio-books",

    # sahiplik
    "owned", "books-i-own", "owned-books", "i-own", "own-it", "have",
    "my-books", "my-library", "library", "borrowed",
    "to-buy", "need-to-buy", "wish-list","on-my-shelf", "my-shelf", "my-book-shelf", "my-bookcase", "my-bookcase",

    # okuma durumu
    "to-read", "currently-reading", "tbr", "maybe", "re-read","re-reads","to-reread", "to-re-read", "currently-reading", "currently-reading-list",
    "dnf", "did-not-finish", "abandoned", "reviewed","re-reading", "reread", "rereading","to-re-read","book-club","book-shelf",
    "personal-library", "personal-collection", "personal-bookshelf", "personal-shelf", "my-bookshelf","unfinished","on-hold",

    # beğeni
    "favorites", "favourites", "favorite", "favorite-series","favourite",
    "4-stars", "5-stars","childhood-favorites", "childhood-favourite", "childhood-favourites",
    "my-favorites","faves",

    # içerik hakkında bir şey söylemeyenler
    "default", "books", "novels", "fiction", "series",
    "part-of-a-series", "first-in-series",
    
    "1001-books-to-read-before-you-die", "1001-books", "1001-books-to-read","1001"
}

def clean_shelves(shelves):
    names = []
    for shelf in shelves:
        name = shelf["name"]
        if name not in NOISE and not name.startswith("read-"):
            names.append(name)
    return " ".join(names)


def is_sequel(title):
    m = re.search(r"#(\d+)", title)
    return m is not None and int(m.group(1)) > 1

df = pd.read_parquet("data/fantasy_books_10k.parquet")
df["shelf_text"] = df["popular_shelves"].apply(clean_shelves)


vectorizer = TfidfVectorizer(token_pattern=r"\S+",min_df=50)
matrix = vectorizer.fit_transform(df['shelf_text'])


query = "Naruto"
matches = df[df['title'].str.contains(query, case=False, regex=False)]


idx = matches.index[0]
print("Choosen book:", df.loc[idx, 'title'])


scores = cosine_similarity(matrix[idx], matrix).flatten()


seen = set(df.loc[idx, 'author'])
results = []

for i in scores.argsort()[::-1]:
    authors = set(df.loc[i, 'author'])
    if i == idx or authors & seen or is_sequel(df.loc[i, 'title']) or not authors:
        continue
    results.append(i)
    seen.update(authors)
    if len(results) >= 10:
        break
    
shelf_names = vectorizer.get_feature_names_out()

for i in results:
    contrib = matrix[idx].multiply(matrix[i]).toarray().flatten()
    best = contrib.argsort()[::-1][:5]
    print(round(scores[i], 2), df.loc[i, 'title'])
    print("   ortak:", [shelf_names[j] for j in best])
    
