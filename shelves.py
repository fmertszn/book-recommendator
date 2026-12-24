import pandas as pd
from collections import Counter

df = pd.read_parquet("data/fantasy_books_10k.parquet")

NOISE = {
    # biçim
    "ebook", "ebooks", "e-book", "e-books", "kindle", "kindle-books",
    "nook", "calibre", "paperback", "audio", "audible",
    "audiobook", "audiobooks", "audio-book", "audio-books",

    # sahiplik
    "owned", "books-i-own", "owned-books", "i-own", "own-it", "have",
    "my-books", "my-library", "library", "borrowed",
    "to-buy", "need-to-buy", "wish-list",

    # okuma durumu
    "to-read", "currently-reading", "tbr", "maybe", "re-read",
    "dnf", "did-not-finish", "abandoned", "reviewed",

    # beğeni
    "favorites", "favourites", "favorite", "favorite-series",
    "4-stars", "5-stars",

    # içerik hakkında bir şey söylemeyenler
    "default", "books", "novels", "fiction", "series",
    "part-of-a-series", "first-in-series",
}

def clean_shelves(shelves):
    names = []
    for shelf in shelves:
        name = shelf["name"]
        
        if name not in NOISE:
            names.append(name)


shelf_counts = Counter()


df["shelf_text"] = df["popular_shelves"].apply(clean_shelves)
print(df.loc[2, "shelf_text"])