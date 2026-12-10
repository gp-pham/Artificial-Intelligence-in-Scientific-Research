import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

os.chdir("Artificial-Intelligence-in-Scientific-Research")
df = pd.read_csv("abstracts_final.csv")

n_cluster = df["cluster_name"].nunique()
frames = list(df["frame"].unique())

clusters = ["Diagnostics", "Marketing", "Cybersecurity", "Laws and rights", 
             "Education", "Sustainability"]

#6 main cluster only
df = df[df["cluster_name"].isin(clusters)]

df_count_frame = pd.crosstab(df["cluster_name"], df["frame"]).reindex(columns = ["gain", "loss", "neutral", "mixed"], fill_value = 0)
df_count_frame["total"] = df_count_frame.sum(axis = 1)
print(df_count_frame)
name_cluster = list(df_count_frame.index)
print(name_cluster)

df_count_frame_pct = df_count_frame[["gain", "loss", "neutral", "mixed"]].div(df_count_frame["total"], axis = 0)*100
df_count_frame_pct = df_count_frame_pct[["gain", "loss", "mixed", "neutral"]]
print(df_count_frame_pct)

frame_counts = {}
frame_counts_pct = {}
for a_frame in frames:
    frame_counts[a_frame] = np.array(df_count_frame[a_frame])
    frame_counts_pct[a_frame] = np.array(df_count_frame_pct[a_frame])
print(frame_counts_pct)

width = 0.8
colors = {"gain": "orange", "loss": "darkorchid", "neutral": "lemonchiffon", "mixed": "mediumaquamarine"}
tfont = {"fontname":"serif"}

fig, ax = plt.subplots()
fig.set_size_inches(10, 8)
bottom = np.zeros(len(name_cluster))

for frame_name, frame_count in frame_counts_pct.items():
    bars = ax.bar(name_cluster, frame_count, width, label = frame_name, bottom = bottom, color = colors[f"{frame_name}"])
    bottom += frame_count

    ax.bar_label(bars, label_type = 'center', fontsize = 8)

plt.rcParams['axes.labelcolor'] = "dimgrey"
plt.rcParams["font.family"] = "serif"

#only show total for charts with count
for i, total in enumerate(list(df_count_frame["total"])):
    ax.annotate(f'{total:,.0f}', xy = (i, 100), xytext = (0, 3),
               textcoords = 'offset points', ha = 'center', va = 'bottom', size = 10, **tfont)


ax.set_xlabel("Clusters", size = 15, **tfont)
ax.tick_params(axis = "both", which = "major", labelsize = 5)
ax.legend(loc= "upper right", bbox_to_anchor =(1.25,0.6), fontsize = 'x-large')

ax.set_title("Gain/ Loss Framing across Clusters", **tfont, size = 17, fontweight = "bold")
ax.set_ylabel("Percent of Frames (%)", size = 15, **tfont)
#ax.set_ylabel("Frame Counts", size = 15, **tfont)

ax.set_xticks([i for i in range(len(name_cluster))])
ax.set_xticklabels(name_cluster, size = 10, **tfont)
#ax.set_xticks([i for i in range(n_cluster)])
#ax.set_xticklabels(name_cluster, rotation = 45, size = 5, **tfont)

#make figure bigger than total by 15%
#ax.set_ylim(0, max(list(df_count_frame["total"]))*1.05)
ax.set_ylim(0, 100*1.05)

#shrink axis by 20%
box = ax.get_position()
ax.set_position([box.x0, box.y0, box.width*0.9, box.height])

#plt.savefig("clusters_frames.png", dpi = 100)
plt.savefig("6_central_clusters_percent.png", dpi = 100)
#plt.savefig("6_central_clusters.png", dpi = 100)
plt.show()