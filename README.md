# Artificial Intelligence in Scientific Research
Semantic and thematic analysis of scientific articles abstracts in 2021-2026

Research Questions:
RQ1: In which fields of study is AI most researched?
RQ2: What is the tone associated with these research on AI: gain/ opportunities; loss/ threats or neutral? 
RQ3: What are the common topics related to AI research (e.g. AI training, AI implementation, AI policy) and these topics are mainly employed by which field of study?

Source: 
+ Dataset: OpenAlex
+ Libraries: spaCy, SentenceTransformers, sklearn, BERTopic

Execution Plan:
1. API call on Open Alex
2. Load onto Pandas dataframes for cleaning and processing
3. spaCy for lemmatization and phrase matching to identify framing of abstracts
4. Embedding and Clustering with SentenceTransformer and SKlearn
5. Topic Modelling with BERTopic
6. Visualization with Plotly and StreamLit
