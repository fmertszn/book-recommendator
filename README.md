# Book Wizard

Enter books you loved and get recommendations with the reasons behind them.
Covers 30,000 books across all genres, from classics to manga.

![Book Wizard search results](docs/screenshot.png)

## How it works

Each book is compared with every other book in three ways:

| Signal | Method | Weight |
|---|---|---|
| Readers who liked both books | Item-based collaborative filtering | 0.6 |
| Shelves readers put the book on | TF-IDF + cosine similarity | 0.3 |
| Meaning of the description | Sentence embeddings (all-MiniLM-L6-v2) | 0.1 |

The scores are normalized and combined. Sequels and repeated authors are
filtered out, and a "Style" setting moves results between popular picks and
hidden gems.

## Results

I hid one liked book from each of 500 readers, gave the system five of their
other liked books, and checked whether the hidden one appeared in the top 10
of 30,000 books.

| Method | recall@10 |
|---|---|
| Recommending the most popular books | 0.082 |
| Reader likes only | 0.184 |
| **Hybrid (0.1 / 0.3 / 0.6)** | **0.188** |

The likes do most of the work. The hybrid is about equal on this test, but
shelves also provide the explanations. The test ranks raw scores, before the
sequel, author and Style adjustments used on the site.

## What I learned

- **Measure before trusting your eyes.** My first version gave lists that looked great, but in an early test it did no better than recommending popular books.
- **What readers like says more than what a book is about.** Adding reader likes improved the results more than descriptions or shelves did.
- **Some bugs don't raise errors.** A missing normalization step quietly pushed famous books to the top. I only noticed because the results looked wrong.
- **Cleaning data is part of the model.** Shelves like "kindle" or "to-read" say nothing about a book, so I filtered them and merged duplicates.

## Run it locally

1. Install the packages (commands for Windows):
   ```
   python -m venv venv
   venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Download these files from the
   [UCSD Goodreads dataset](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)
   into `data/`: `goodreads_books.json.gz`, `goodreads_book_authors.json.gz`,
   `goodreads_interactions.csv`, `book_id_map.csv`
3. Prepare the data, once and in this order:
   ```
   python build_books.py
   python add_covers.py
   python embed_books.py
   python build_likes.py
   ```
4. Start the site: `fastapi dev app.py`

## Limitations

- The data ends in 2017, so newer books are missing.
- Only books with English descriptions are included.

## Data

Collected by Mengting Wan and Julian McAuley (UCSD), for academic use only.
It is not included in this repository.