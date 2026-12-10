from sentence_transformers import SentenceTransformer
import pandas as pd
import os
import numpy as np

"""
Embedding abstracts 
"""

os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("abstracts_new_cleaned.csv")

embedder = SentenceTransformer("all-MiniLM-L6-v2")

#normalize embeddings to uniformize vectors lengths, easier and faster vector ranking, and more stable output
embeddings = embedder.encode(df["abstract"].tolist(), normalize_embeddings=True)
np.save("embeddings_new.npy", embeddings)






