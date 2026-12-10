import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import math

"""
visualize the framing changes (count and percentage) over time 2021-2026
"""

os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("framed_new_abstracts.csv", header = 0)

frames = df["frame"].unique()
years = sorted(df["year"].unique())
print(years)
years_string = [str(a_year) for a_year in years]

df_plot = pd.crosstab(df["year"],df["frame"]).reindex(columns = ["gain", "loss", "neutral", "mixed"], fill_value = 0)
print(df_plot)

totals = []
for i in range(len(years)):
    a_total = df_plot.iloc[i].sum()
    totals.append(a_total)

df_plot_pct = round(df_plot.div(totals, axis = 0)*100, 3)
print(df_plot_pct)

#show growth in percentage compared to starting point for clearer visualization

tfont = {"fontname":"serif"}
plt.rcParams["font.family"] = "serif"

list_max = list(df_plot_pct["gain"]-df_plot_pct["gain"].iloc[0])
list_min = list(df_plot_pct["loss"]-df_plot_pct["loss"].iloc[0])
list_neutral = list(df_plot_pct["neutral"]-df_plot_pct["neutral"].iloc[0])
list_mixed = list(df_plot_pct["mixed"]-df_plot_pct["mixed"].iloc[0])

fig, ax = plt.subplots()
fig.set_size_inches(8, 8)
gline = plt.plot([i for i in range(1, len(years)+1)], list_max, linestyle = "solid", marker = 'o', color = "orange", label = "Gain")
lline = plt.plot([i for i in range(1, len(years)+1)], list_min, linestyle = "solid", marker = 'o', color = "darkorchid", label = "Loss")
nline = plt.plot([i for i in range(1, len(years)+1)], list_neutral, linestyle = "dashed", marker = 'o', color = "gold", label = "Neutral", alpha = 0.5)
nline = plt.plot([i for i in range(1, len(years)+1)], list_mixed, linestyle = "dashdot", marker = 'o', color = "mediumaquamarine", label = "Mixed", alpha = 0.5)


max_point = max(list_max)
min_point = min(list_min)

#annotate differences on line
ax.annotate(f'+{max_point:,.0f}%', xy =(np.argmax(list_max), max_point), xytext = (3.4, 10.6), size = 11, color = "orange")
ax.annotate(f'+{list_max[-1]:,.0f}%', xy =(len(list_max)-1, list_max[-1]), xytext = (5.5, 7.7), size = 11, color = "orange")

ax.annotate(f'{min_point:,.0f}%', xy =(np.argmin(list_min), min_point), xytext = (2.9, -4.8), size = 11, color = "darkorchid")
ax.annotate(f'{list_min[-1]:,.0f}%', xy =(len(list_min)-1, list_min[-1]), xytext = (5.8, -1), size = 11, color = "darkorchid")

ax.annotate(f'{list_neutral[-1]:,.0f}%', xy =(len(list_neutral)-1, list_neutral[-1]), xytext = (5.8, -7.6), size = 11, color = "gold")
ax.annotate(f'+{list_mixed[-1]:,.0f}%', xy =(len(list_mixed)-1, list_mixed[-1]), xytext = (5.8, 2), size = 11, color = "mediumaquamarine")

ax.set_title("Gain/ Loss frame changes compared to 2021", size = 13.5, **tfont, fontweight = "bold")
ax.set_xticks([i for i in range(1, len(years)+1)])
ax.set_xticklabels(years)
ax.set_ylabel("Frame change by percentage (%)", size = 13.5, **tfont)
ax.set_xlabel("Years", size = 13.5, **tfont)
ax.legend(loc = "upper left", fontsize = "large")



box = ax.get_position()
ax.set_position([box.x0, box.y0, box.width, box.height])


plt.savefig("Changes_in_percent_of_frames", dpi = 100)
plt.show()