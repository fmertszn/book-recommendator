from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np

df = pd.read_parquet("data/books_30k.parquet")

model = SentenceTransformer('all-MiniLM-L6-v2')

descriptions = df['description'].tolist()
embeddings = model.encode(descriptions, show_progress_bar=True)

print("Embeddings shape:", embeddings.shape)

np.save("data/embeddings_30k.npy", embeddings)