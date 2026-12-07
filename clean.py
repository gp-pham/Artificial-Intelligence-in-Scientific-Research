import pandas as pd
import os

os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("abstracts_600.csv")
#perform checks
print("total NA:", df.isna().sum())
print(df.shape())
print(df.head(5))

#several criteria for abstracts:
#first: > 22 words and < 500: too short or too long could be placeholder or body text; is chosen after reading through some texts
word_count = df["abstract"].str.split().str.len()
df["word_count"] = word_count

print("too short:", (df["word_count"] < 22).sum())
print("too long:", (df["word_count"] > 500).sum())
print("total removed:", (df["word_count"] < 22).sum() + (df["word_count"] > 500).sum())
df = df.drop(df[df["word_count"]>500].index)
df = df.drop(df[df["word_count"]<22].index)
df = df.reset_index(drop = True)
print("total after drop abstracts by length:", len(df))

#second: check if the abstract is not an abstract - by ending in the middle, etc.
df["last_char"] = df["abstract"].str[-1]
#print(df["last_char"].value_counts().head(20))

flagged = df[~df["last_char"].isin([".","?","]",")",'"',"$"])].index
print("not abstract:", len(flagged))
df = df.drop(flagged).reset_index(drop=True)
print("total after drop not abstracts:", len(df))

#manual semantic check drop
df = df.drop(21).reset_index(drop=True)
df = df.drop(36).reset_index(drop=True)
print("total after semantic check:", len(df))


df.to_csv("abstracts_cleaned.csv", index = False)
