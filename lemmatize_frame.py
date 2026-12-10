import pandas as pd
import spacy as sp
from spacy.matcher import Matcher, PhraseMatcher
from spacy.util import filter_spans
from collections import Counter
import os

"""
For tokenizing and lemmatizing text, and label gain/loss frame based on predefined word lists
"""

os.chdir("Artificial-Intelligence-in-Scientific-Research")
nlp = sp.load("en_core_web_md")
df = pd.read_csv("abstracts_new_cleaned.csv")
#df_test = df.iloc[0:44]

#create a list of lemmas using hand-coding and Claude generation -> refine by reading the results and cross-check with human eval
gain_words = ["benefit", "beneficial", "advancement", "advance", "empower", "empowerment",
              "enhance", "enhancement", "improve", "improvement", "unburden", "augment", 
              "accelerate", "strengthen", "boost", "elevate", "outperform", "profit", 
              "growth", "promise", "promising", "efficient", "efficiency", "advantage", 
              "opportunity", "success", "productivity"]
gain_phrases = ["profound impact", "improve efficiency", "significant potential",  "potential benefit"
                "technological advancement", "technological development", "significantly improve"]

loss_words = ["risk", "risky", "harm", "harmful", "threat", "threaten",
              "danger", "endanger", "disrupt", "disruption", "degrade", "degradation", 
              "failure", "harm", "drawback", "vulnerability", "burden", "cost", "loss", 
              "decline", "misuse", "displacement", "unemployment", "inequality", "uncertainty", 
              "misinformation", "anxiety"]
loss_phrases = ["biodiversity loss", "economic cost", "ethical concern", "ethical issue", "data privacy issue", 
                "data privacy concern", "legal concern", "lack of transparency", "cybersecurity risk"]

#phrases common in scientific research so it would be best to ignore them
ignore_phrases = ["negative correlation", "algorithmic bias", "limitation", "challenge", "concern", 
                  "AI technological advancement", "AI technological development", "ethical consideration"
                  "rapid development"]

#phrase matcher matching single words on lemmas
matcher = Matcher(nlp.vocab)
gain_pattern = [{"LEMMA": {"IN": gain_words}}]
loss_pattern = [{"LEMMA": {"IN": loss_words}}]
matcher.add("gain", [gain_pattern])
matcher.add("loss", [loss_pattern])

#phrase matcher matching multiple-word phrases on lemmas
phrase_matcher = PhraseMatcher(nlp.vocab, attr="LEMMA")
phrase_matcher.add("gain", list(nlp.pipe(gain_phrases)))
phrase_matcher.add("loss", list(nlp.pipe(loss_phrases)))
phrase_matcher.add("ignore", list(nlp.pipe(ignore_phrases)))

#get spans from the doc, filter spans to remove duplicates and get the longest span
def get_spans(doc):
    spans = list(matcher(doc, as_spans= True)) + list(phrase_matcher(doc, as_spans = True))
    return filter_spans(spans)

def count_framing(doc):
    gain_hits, loss_hits = Counter(), Counter()
    gain, loss = 0, 0
    for span in get_spans(doc):
        if span.label_ == "ignore":
            continue
        if span.label_ == "gain":
            gain += 1
            gain_hits[span.lemma_.lower()] += 1
        elif span.label_ == "loss":
            loss += 1
            loss_hits[span.lemma_.lower()] += 1
    return gain, loss, len(doc), gain_hits, loss_hits

total_gain_hits, total_loss_hits = Counter(), Counter() #total hit
gain_per_docs, loss_per_docs = Counter(), Counter() #frame hit over docs
gain, loss, tokens = [], [], []
for doc in nlp.pipe(df["abstract"], batch_size = 50):
    n_gain, n_loss, n_tokens, gain_hits, loss_hits = count_framing(doc)
    gain.append(n_gain)
    loss.append(n_loss)
    tokens.append(n_tokens)
    total_gain_hits.update(gain_hits)
    total_loss_hits.update(loss_hits)
    gain_per_docs.update(set(gain_hits))
    loss_per_docs.update(set(loss_hits))

df["gain"] = gain
df["loss"] = loss
df["token_count"] = tokens

def label_frame(gain, loss):
    if gain == 0 and loss == 0:
        return "neutral"
    if gain + loss >= 7:
        if abs(gain-loss)<=1:
            return "mixed"
        elif gain-loss >= 2:
            return "gain"
        elif loss-gain >= 2:
            return "loss"
    else:
        if gain - loss >= 1:
            return ("gain")
        elif loss - gain >= 1:
            return ("loss")
        else:
            return ("mixed")

labels = []
for gain_score, loss_score in zip(df["gain"], df["loss"]):
    a_label = label_frame(gain_score, loss_score)
    labels.append(a_label)

df["frame"] = labels
print(df["frame"].value_counts())
#gain: 5313, loss: 1089, neutral: 2086, mixed: 718 



print("gain:", total_gain_hits.most_common(30))
print("loss:", total_loss_hits.most_common(30))
print("gain hits over all docs:", gain_per_docs.most_common(30))
print("loss hits over all docs:", loss_per_docs.most_common(30))

df.to_csv("framed_new_abstracts.csv", index = False)