from collections import Counter
import pandas as pd
import os
import spacy
import random

os.chdir("Artificial-Intelligence-in-Scientific-Research")
nlp = spacy.load("en_core_web_md")

df = pd.read_csv("abstracts_cleaned.csv", header = 0)
abstracts = df["abstract"]
docs = list(nlp.pipe(abstracts))

#keep counter of relevant tags only
keep_pos = {"NOUN", "VERB", "ADJ", "ADV"}

def get_phrases(doc):
    phrases = []
    for a_token, next_token in zip(doc, doc[1:]):
        if a_token.is_alpha and next_token.is_alpha and not a_token.is_stop and not next_token.is_stop and a_token.pos_ in keep_pos and next_token.pos_ in {"NOUN", "ADJ"}:
            phrases.append(f"{a_token.lemma_.lower()} {next_token.lemma_.lower()}")
    return phrases

#create 2 counters to count seperate things -> frequencies of a relevant token occurred in a doc, and list of relvant token
token_freq_per_doc, token_per_docs, phrase_freq_per_doc, phrase_per_docs = Counter(), Counter(), Counter(), Counter()

for doc in docs:
    phrase_list = get_phrases(doc)
    phrase_freq_per_doc.update(phrase_list)
    phrase_per_docs.update(set(phrase_list))

    rel_tokens = []
    for a_token in doc:
        if a_token.is_alpha and a_token.pos_ in keep_pos and not a_token.is_stop:
            rel_tokens.append((a_token.lemma_.lower(), a_token.pos_))
    token_freq_per_doc.update(rel_tokens)
    token_per_docs.update(set(rel_tokens))

total_lemmas = pd.DataFrame()
lemmas, poss, lemmas_freq, docs_freq = [], [], [], []
for (lemma, pos) in token_freq_per_doc:
    lemmas.append(lemma)
    poss.append(pos)
    lemmas_freq.append(token_freq_per_doc[(lemma, pos)])
    docs_freq.append(token_per_docs[(lemma, pos)])

total_lemmas["lemma"] = lemmas
total_lemmas["pos"] = poss
total_lemmas["count"] = lemmas_freq
total_lemmas["n_doc"] = docs_freq
total_lemmas = total_lemmas.sort_values(["n_doc", "count"], ascending = False)


#print(total_lemmas.head(50))

#remove top 21 words that are generic
total_lemmas_2 = total_lemmas.iloc[21:]
#print(total_lemmas_2.head(50))

phrase_df = pd.DataFrame()
phrases, phrase_freq, phrase_doc_freq = [], [], []
for a_phrase in phrase_per_docs:
    phrases.append(a_phrase)
    phrase_freq.append(phrase_freq_per_doc[a_phrase])
    phrase_doc_freq.append(phrase_per_docs[a_phrase])
phrase_df["phrase"] = phrases
phrase_df["count"] = phrase_freq
phrase_df["n_doc"] = phrase_doc_freq
phrase_df = phrase_df.sort_values("count", ascending = False)

def get_context(term, docs, n=10, window=8):
    parts = term.split()
    length = len(parts)
    hits = []
    for index, doc in enumerate(docs):
        lemmas = [a_token.lemma_.lower() for a_token in doc]
        for start_index in range(len(lemmas) - length + 1):
            end_index = start_index + length
            if lemmas[start_index : end_index] == parts:
                left = doc[max(0, start_index - window) : start_index].text
                match = doc[start_index : end_index].text
                right = doc[end_index : end_index + window].text
                hits.append((index, f"{left} ({match}) {right}"))
    for i, term_context in random.sample(hits, min(n, len(hits))):
        print(i, ".", term_context)
    print(f"{term} has {len(hits)} hits")


#get_context("technological advancement", docs)
print(phrase_df.iloc[0:20])