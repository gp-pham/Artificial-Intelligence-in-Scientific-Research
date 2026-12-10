import pandas as pd
import os
from langdetect import detect

"""
For checking data and cleaning data
"""
os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("abstracts_raw.csv")

#Perform checks:
print("total NA:", df.isna().sum()) #only authors return NA => not relevant for analysis so could be ignored
print("total duplicated:", df.duplicated(subset = "abstract").sum())
#print("see duplicated:", df["abstract"][df.duplicated(subset = "abstract",keep = False)])
print("shape:", df.shape)
print(df[["title", "year", "author"]].head(5))
print(df["year"].value_counts())

#drop duplicates
print("start:", len(df["abstract"]))
df = df.drop_duplicates(["abstract"], keep = "first")
print("after drop duplicates:", len(df["abstract"]))

#several criteria for abstracts:
#first: < 25 words and > 500: too short or too long could be placeholder or body text; 
#criteria chosen after reading through some texts
df["word_count"] = df["abstract"].str.split().str.len()

print("too short:", (df["word_count"] < 25).sum())
print("too long:", (df["word_count"] > 500).sum())
print("total removed:", (df["word_count"] < 22).sum() + (df["word_count"] > 500).sum())
df = df.drop(df[df["word_count"]>500].index)
df = df.drop(df[df["word_count"]<25].index)
df = df.reset_index(drop = True)
print("after drop by length:", len(df))
#print("with all word count:", df["word_count"].describe())

#second: check if the abstract is not an abstract - by ending in the middle, etc.
df["last_char"] = df["abstract"].str[-1]
#print(df["last_char"].value_counts().head(20))

flagged = df[~df["last_char"].isin([".","?","]",")",'"','”',"$","0","1","2","3","4","5","6","7","8","9", "I", "。", "'", "["])]

#phrases that usually does not end the sentence with a "."
phrase1 = "This article is categorized under:"
phrase2 = "Published:"
phrase3 = "keywords:"
phrase4 = "key words:"
mask1 = flagged["abstract"].str.contains(phrase1, regex = False, na = False)
mask2 = flagged["abstract"].str.contains(phrase2, regex = False, na = False)
mask3 = flagged["abstract"].str.lower().str.contains(phrase3, regex = False, na = False)
mask4 = flagged["abstract"].str.lower().str.contains(phrase4, regex = False, na = False)
with_phrase = mask1 | mask2 | mask3 | mask4 

#print("remove from flagged:", with_phrase.sum())
to_drop = flagged.index[with_phrase]
flagged = flagged.drop(to_drop)

print("not abstract:", len(flagged))
df = df.drop(flagged.index).reset_index(drop=True)
print("after drop not abstracts:", len(df))

#drop abstracts with non-english text using langdetect
lang = []
for an_abstract in df["abstract"]:
    lang.append(detect(an_abstract))
df["lang"] = lang
df = df.drop(df[df["lang"]!= 'en'].index)
print("after drop not english:", len(df))

print("counts per year:")
print(df["year"].value_counts())
#2021:1064
#2022:1261
#2023:1868
#2024:2342
#2025:1672
#2026:999

print("total abstracts after cleaned:",len(df["abstract"]))
#total: 9206

#df.to_csv("abstracts_new_cleaned.csv", index = False)
