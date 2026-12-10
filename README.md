# Artificial Intelligence in Scientific Research
Semantic and thematic analysis of scientific articles abstracts in 2021-2026

Research Questions:
**RQ1**: From 2021-2026, what is the distribution of frames of the scientific articles on Artificial Intelligence?
**RQ2**: Which broad domains do these scientific articles fall into? and how are gain/loss framed articles distributed within these domains?

Source: 
+ Dataset: OpenAlex
+ Libraries: spaCy, Langdetect, SentenceTransformers, sklearn, matplotlib

Execution Plan:
1. API call on Open Alex
2. Load onto Pandas dataframes for cleaning and processing
3. spaCy for lemmatization and phrase matching to identify framing of abstracts
4. Embedding with SentenceTransformer
5. Clustering and Labelling with SKlearn KMeans and TfidfVectorizer
6. Visualization with matplotlib
