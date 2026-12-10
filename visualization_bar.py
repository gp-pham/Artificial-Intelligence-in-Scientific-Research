import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

"""
visualize the framing changes (count or percentage) over time 2021-2026
"""

os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("abstracts_final.csv")

frames = df["frame"].unique()
years = sorted(df["year"].unique())
years_string = [str(a_year) for a_year in years]

df_plot = pd.crosstab(df["year"],df["frame"]).reindex(columns = ["gain", "loss", "neutral", "mixed"], fill_value = 0)
print(df_plot)

totals = []
for i in range(len(years)):
    a_total = df_plot.iloc[i].sum()
    totals.append(a_total)

df_plot_pct = round(df_plot.div(totals, axis = 0)*100, 3)
print(df_plot_pct)

#print(df_plot.shape)
#print(np.array(df_plot["gain"]))

frame_counts = {}
frame_counts_pct = {}
for a_frame in frames:
    frame_counts[a_frame] = np.array(df_plot[a_frame])
    frame_counts_pct[a_frame] = np.array(df_plot_pct[a_frame])

width = 0.7
colors = {"gain": "orange", "loss": "darkorchid", "neutral": "lemonchiffon", "mixed": "mediumaquamarine"}
tfont = {"fontname":"serif"}

fig, ax = plt.subplots()
bottom = np.zeros(len(years))
fig.set_size_inches(12, 9)

for frame_name, frame_count in frame_counts_pct.items():
    bars = ax.bar(years_string, frame_count, width, label = frame_name, bottom = bottom, color = colors[f"{frame_name}"])
    bottom += frame_count

    ax.bar_label(bars, label_type = 'center', fontsize = 9)

plt.rcParams['axes.labelcolor'] = "dimgrey"
plt.rcParams["font.family"] = "serif"

#show total on top of the bar
#for i, total in enumerate(totals):
#    ax.annotate(f'n = {total:,.0f}', xy = (i, total), xytext = (0, 3),
#               textcoords = 'offset points', ha = 'center', va = 'bottom', size = 10)
for i, total in enumerate(totals):
    ax.annotate(f'n = {total:,.0f}', xy = (i, 100), xytext = (0, 3),
                textcoords = 'offset points', ha = 'center', va = 'bottom', size = 10)



ax.set_xlabel("Years", size = 13.5, **tfont)
ax.tick_params(axis = "both", which = "major", labelsize = 10)
ax.legend(loc= "upper right", bbox_to_anchor =(1.3, 0.6), fontsize = 'x-large')

ax.set_title("AI framing in scientific articles by Percentage (2021-2026)", **tfont, size = 15, fontweight = "bold")
ax.set_ylabel("Percent of Articles (%)", size = 13.5, **tfont)
#ax.set_title("AI framing in scientific articles (2021-2026)", **tfont, size = 15, fontweight = "bold")
#ax.set_ylabel("Article Counts", size = 13.5, **tfont)

#make figure bigger than total by 15%
#ax.set_ylim(0, max(totals)*1.15)
ax.set_ylim(0, 100*1.15)

#shrink axis by 20%
box = ax.get_position()
ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])

#plt.savefig("frame_over_time_percent.png", dpi = 100)
#plt.savefig("frame_over_time.png", dpi = 100)
plt.show()