from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score
import pandas as pd
import os
import numpy as np

"""
For clustering and labelling using tf-idf scores
"""

os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("abstracts_new_cleaned.csv")

embeddings = np.load("embeddings_new.npy")

#for evaluating quality of clustering based on number of initial clusters (n_clusters)
#for n_centers in range(8, 30):
#    km_model_test = KMeans(n_clusters = n_centers, n_init = 10, random_state = 0).fit(embeddings)
#    silhouette_average = silhouette_score(embeddings, km_model_test.labels_) #average scores of all values in each sample
#    print(n_centers,": ", round(silhouette_average, 3))

num_clusters = 16
km_model = KMeans(n_clusters = num_clusters, n_init = 10, random_state = 0)
dist = km_model.fit_transform(embeddings)
print(dist.shape)
df["cluster"] = km_model.labels_
df["dist_to_center"] = dist.min(axis = 1)
print(df["cluster"].value_counts().sort_index())

common_words = {"ai", "artificial", "intelligence", "artificial intelligence", 
                "paper", "study", "research", "use", "using", "article", "impact", 
                "including", "field"}
stop_words = list(ENGLISH_STOP_WORDS | common_words)

tf = TfidfVectorizer(stop_words = stop_words, ngram_range = (1,2) , min_df = 3, max_df = 0.4, max_features = 8000)
tf_matrix = tf.fit_transform(df["abstract"]) #stores idf score about some term (col) in some abstract (row)
terms = np.array(tf.get_feature_names_out()) #stores which term and which abstract
#print(tf_matrix.shape[1]) #number of columns of the matrix -> vocab size

for i in range(num_clusters):
    mask = (df["cluster"] == i).values  # matrix of boolean values
    avg_matrix = tf_matrix[mask].mean(axis=0) # matrix of avg values per terms of cluster[i]
    avg_array = np.asarray(avg_matrix)[0] #convert to array
    cluster_center_top_10 = terms[np.argsort(-avg_array)[:10]] #argsort to get index of values from smallest to largest without sorting
    print(f" Cluster {i} (n = {mask.sum()}): {', '.join(cluster_center_top_10)}")

df.to_csv("abstracts_new_clusters.csv", index = False)
