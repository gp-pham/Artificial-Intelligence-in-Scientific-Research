import pandas as pd
import spacy as sp
from spacy.matcher import Matcher, PhraseMatcher
from spacy.util import filter_spans
from collections import Counter
import os

os.chdir("Artificial-Intelligence-in-Scientific-Research")
nlp = sp.load("en_core_web_md")
df = pd.read_csv("abstracts_cleaned.csv")
#df_test = df.iloc[0:44]

#create a list of lemmas using hand-coding and Claude generation -> refine by reading the results and cross-check with human eval
gain_words = ["benefit", "advantage", "opportunity", "enhance", "empower", "unburden",
              "augment", "accelerate", "strengthen", "boost", "efficient", "elevate", 
              "success", "improve", "improvement", "profit", "growth", "promise", 
              "promising", "productivity", "outperform", "superior"]
gain_phrases = ["profound impact", "improve efficiency", "significant potential", 
                "technological advancement", "technological development", "significantly improve"]

#challenge, concern, limitation is frequently used in scientific articles
loss_words = ["risk", "harm", "threat", "danger", "endanger",
              "drawback", "vulnerability", "burden", "cost", "loss", "decline", "degrade",
              "failure", "misuse", "disruption", "displacement", "unemployment",
              "inequality", "uncertainty", "misinformation", "anxiety"]
loss_phrases = ["biodiversity loss", "economic cost", "ethical concern", "data privacy issue", 
                "data privacy concern" "legal concern", "lack of transparency", "cybersecurity risk"]

#phrases common in scientific research so it would be best to ignore them
#also AI technological advancement/ development would be discussing about AI's own development
ignore_phrases = ["negative correlation", "algorithmic bias", "limitation", "challenge", "concern", 
                  "AI technological advancement", "AI technological development", "ethical consideration"]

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
            continue
        if span.label_ == "gain":
            gain += 1
            gain_hits[span.lemma_.lower()] += 1
        elif span.label_ == "loss":
            loss += 1
            loss_hits[span.lemma_.lower()] += 1
    return gain, loss, len(doc), gain_hits, loss_hits

total_gain_hits, total_loss_hits = Counter(), Counter()
gain, loss, negated, tokens = [], [], [], []
for doc in nlp.pipe(df["abstract"], batch_size = 50):
    n_gain, n_loss, n_tokens, gain_hits, loss_hits = count_framing(doc)
    gain.append(n_gain)
    loss.append(n_loss)
    tokens.append(n_tokens)
    total_gain_hits.update(gain_hits)
    total_loss_hits.update(loss_hits)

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
#print(df["frame"].value_counts())
#df_test.to_csv("abstracts_with_frame_test.csv", index = False)

#print("gain:", total_gain_hits.most_common(20))
#print("loss:", total_loss_hits.most_common(20))

df.to_csv("framed_abstracts.csv", index = False)