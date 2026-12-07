from sentence_transformers import SentenceTransformer
import pandas as pd
import os
import numpy as np

os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("abstracts_cleaned.csv")

embedder = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embedder.encode(df["abstract"].tolist(), normalize_embeddings=True)
np.save("embeddings.npy", embeddings)






