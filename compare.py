import pandas as pd
from pandas.plotting import table
import os
import matplotlib.pyplot as plt

os.chdir("Artificial-Intelligence-in-Scientific-Research")

df = pd.read_csv("framed_abstracts.csv")
df = df[0:44]
df_hand_code = pd.read_csv("abstracts_hand_code.csv")


df_compare = pd.DataFrame()
df_compare["title"] = df_hand_code["title"]
df_compare["hand_code_frame"] = df_hand_code["hand_code_frame"].replace("g","gain").replace("l", "loss").replace("n","neutral").replace("m","mixed")
df_compare["frame"] = df["frame"]
df_compare["gain"] = df["gain"]
df_compare["loss"] = df["loss"]
df_compare["negated"] = df["negated"]
df_compare["hand_code_topic"] = df_hand_code["topic_description"]


matched = []
for hand_frame, frame in zip(df_compare["hand_code_frame"], df_compare["frame"]):
    if hand_frame == frame:
        matched.append("yes")
    else:
        matched.append("no")
df_compare["matched"] = matched

print(df_compare["frame"].value_counts())
print(df_compare["hand_code_frame"].value_counts())
print(df_compare["matched"].value_counts())
#df_compare.to_csv("abstracts_compare.csv", index = False)

mask = df_compare["matched"] == "no"
print(df_compare[mask])