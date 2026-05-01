"""
STEP 4: Combined Analysis — Semantic Clusters × Temporal Framing
=================================================================
Merges Step 2 (RD semantic clusters) with Step 3 (temporal framing)
into a single 2D portrait per exhibit.

Outputs:
  step4_combined_scatter.png  -- past vs future, coloured by semantic cluster
  step4_matrix_overview.png   -- full portrait matrix (all dimensions)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# LOAD & MERGE
# ─────────────────────────────────────────────
df_c = pd.read_csv("exhibition_data_with_clusters.csv")
df_t = pd.read_csv("exhibition_data_with_temporal.csv")
df   = df_c.merge(df_t[["object_id","narr_past","narr_present","narr_future",
                          "rd_future","arc_end","arc"]], on="object_id")

# Short label
df["short"] = df.apply(lambda r: f"#{r['object_id']}·{r['object_name'].split()[0]}", axis=1)

ISLAND_COLORS  = {1:"#E07B54", 2:"#5B9E6B", 3:"#4A7DB5", 4:"#9B6BB5"}
ISLAND_NAMES   = {1:"Island 1 · Ritual", 2:"Island 2 · Future Lab",
                  3:"Island 3 · Sea",    4:"Island 4 · Knowledge"}
# TF-IDF clusters: 0=majority, 1=outlier pair, 2=material cluster (Birch+Hair+Container)
CLUSTER_COLORS = {0:"#F0A500", 1:"#E84B4B", 2:"#3AAFA9"}
CLUSTER_NAMES  = {0:"Cluster 2 · Relational (16 objects)",
                  1:"Cluster 1 · Philosophical outlier (#13)",
                  2:"Cluster 3 · Material-body (Birch+Hair+Container)"}

ARC_MARKER  = {"past":"^", "present":"o", "future":"*", "neutral":"s"}
ARC_LABEL   = {"past":"ends Past ▲", "present":"ends Present ●",
               "future":"ends Future ★", "neutral":"ends Neutral ■"}
ARC_COLOR_M = {"past":"#C0392B", "present":"#2980B9", "future":"#27AE60", "neutral":"#999"}

# ─────────────────────────────────────────────
# FIG 1: PAST vs FUTURE scatter, colour=cluster, marker=arc-end, size=present
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 9))
fig.patch.set_facecolor("#F8F6F2")
ax.set_facecolor("#F8F6F2")
for sp in ax.spines.values(): sp.set_visible(False)

# Background quadrant shading
ax.axvspan(0,   0.5, ymin=0, ymax=0.5, color="#FDEBD0", alpha=0.4, zorder=0)
ax.axvspan(0.5, 1.0, ymin=0, ymax=0.5, color="#FADBD8", alpha=0.4, zorder=0)
ax.axvspan(0,   0.5, ymin=0.5, ymax=1, color="#D5F5E3", alpha=0.4, zorder=0)
ax.axvspan(0.5, 1.0, ymin=0.5, ymax=1, color="#D6EAF8", alpha=0.4, zorder=0)
ax.text(0.12, 0.27, "Present-critique\n(past light, future light)",
        fontsize=8, color="#AAA", ha="center", style="italic")
ax.text(0.65, 0.27, "Deep historical\n(past heavy)",
        fontsize=8, color="#AAA", ha="center", style="italic")
ax.text(0.12, 0.72, "Future vision\n(past light)",
        fontsize=8, color="#AAA", ha="center", style="italic")
ax.text(0.65, 0.72, "Full arc\n(past heavy → future)",
        fontsize=8, color="#AAA", ha="center", style="italic")
ax.axvline(0.5, color="#CCCCCC", lw=1, ls="--", zorder=1)
ax.axhline(0.5, color="#CCCCCC", lw=1, ls="--", zorder=1)

for _, row in df.iterrows():
    cx  = row["narr_past"]
    cy  = row["narr_future"]
    sz  = 180 + row["narr_present"] * 600   # bigger = more present
    cl  = CLUSTER_COLORS.get(row["cluster_best"], "#AAAAAA")
    mk  = ARC_MARKER.get(row["arc_end"], "o")
    ec  = ARC_COLOR_M.get(row["arc_end"], "#999")
    ax.scatter(cx, cy, s=sz, color=cl, marker=mk,
               edgecolors=ec, linewidths=1.8, alpha=0.88, zorder=3)
    ax.annotate(row["short"], (cx, cy),
                textcoords="offset points", xytext=(7, 5),
                fontsize=7.5, color="#2C2C2C")

ax.set_xlabel("PAST proportion in narrative  (→ more historical grounding)", fontsize=11)
ax.set_ylabel("FUTURE proportion in narrative  (→ more forward vision)", fontsize=11)
ax.set_xlim(0, 1); ax.set_ylim(0, 0.45)
ax.set_title("Exhibit Portrait: Historical Grounding × Future Orientation\n"
             "Colour = semantic cluster (RD principle)  |  "
             "Marker shape = how narrative ends  |  "
             "Dot size = present-critique intensity",
             fontsize=12, fontweight="bold", color="#2C2C2C", pad=14)

# Legends
cluster_handles = [mpatches.Patch(color=CLUSTER_COLORS[c], label=CLUSTER_NAMES[c])
                   for c in sorted(CLUSTER_COLORS)]
arc_handles = [Line2D([0],[0], marker=ARC_MARKER[k], color="w",
                      markerfacecolor="#666", markeredgecolor=ARC_COLOR_M[k],
                      markersize=9, label=ARC_LABEL[k])
               for k in ["past","present","future"]]
size_handles = [Line2D([0],[0], marker="o", color="w", markerfacecolor="#AAAAAA",
                       markersize=s, label=f"Present ~ {int((s**2-180)/600*100)}%")
                for s in [8, 13, 18]]

leg1 = ax.legend(handles=cluster_handles, loc="upper left",
                 fontsize=8.5, title="Semantic cluster", title_fontsize=9,
                 framealpha=0.9, edgecolor="#CCC")
ax.add_artist(leg1)
leg2 = ax.legend(handles=arc_handles, loc="upper right",
                 fontsize=8.5, title="Narrative ending", title_fontsize=9,
                 framealpha=0.9, edgecolor="#CCC")
ax.add_artist(leg2)

ax.tick_params(colors="#888", labelsize=9)
plt.tight_layout()
plt.savefig("step4_combined_scatter.png", dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("Saved: step4_combined_scatter.png")

# ─────────────────────────────────────────────
# FIG 2: FULL PORTRAIT MATRIX  (all dimensions per object)
# ─────────────────────────────────────────────
fig2 = plt.figure(figsize=(18, 14))
fig2.patch.set_facecolor("#F8F6F2")
fig2.suptitle("Full Exhibit Portrait — Semantic Cluster × Temporal Framing × Island",
              fontsize=14, fontweight="bold", color="#2C2C2C", y=0.98)

gs = gridspec.GridSpec(3, 1, figure=fig2, hspace=0.55)

objects_sorted = df.sort_values(["island_id","object_id"]).reset_index(drop=True)
n = len(objects_sorted)
x = np.arange(n)
labels = objects_sorted["short"].tolist()
island_ids = objects_sorted["island_id"].tolist()

# ── Row 1: Temporal stacked bar ────────────────────────────────────────────
ax1 = fig2.add_subplot(gs[0])
ax1.set_facecolor("#F8F6F2")
pv  = objects_sorted["narr_past"].values
prv = objects_sorted["narr_present"].values
fv  = objects_sorted["narr_future"].values
tot = np.where(pv+prv+fv==0, 1, pv+prv+fv)
pn, prn, fn = pv/tot, prv/tot, fv/tot

ax1.bar(x, pn,  0.7, label="Past",    color="#C0392B", alpha=0.85)
ax1.bar(x, prn, 0.7, bottom=pn,       label="Present", color="#2980B9", alpha=0.85)
ax1.bar(x, fn,  0.7, bottom=pn+prn,   label="Future",  color="#27AE60", alpha=0.85)
for i, iid in enumerate(island_ids):
    ax1.bar(i, 0.04, 0.7, bottom=-0.05, color=ISLAND_COLORS[iid], alpha=0.85)
ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.5)
ax1.set_ylabel("Proportion", fontsize=9); ax1.set_ylim(-0.07, 1.1)
ax1.set_title("① Temporal Distribution (narrative text)", fontsize=10, fontweight="bold")
ax1.legend(ncol=3, fontsize=8, loc="upper right", framealpha=0.8)
for sp in ax1.spines.values(): sp.set_visible(False)

# ── Row 2: RD future vs narrative future divergence ───────────────────────
ax2 = fig2.add_subplot(gs[1])
ax2.set_facecolor("#F8F6F2")
rd_f  = objects_sorted["rd_future"].values
narr_f = fv / tot
gap = rd_f - narr_f   # positive = RD def more future-oriented than narrative

bar_c = ["#27AE60" if g >= 0 else "#C0392B" for g in gap]
ax2.bar(x, rd_f,   0.35, label="RD definition future",   color="#27AE60", alpha=0.75)
ax2.bar(x+0.38, narr_f, 0.35, label="Narrative future", color="#2980B9", alpha=0.75)
ax2.set_xticks(x+0.19)
ax2.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.5)
ax2.set_ylabel("Future proportion", fontsize=9)
ax2.set_title("② Future-orientation Gap: RD Definition vs. Narrative Body\n"
              "Green bar = RD definition   Blue bar = Narrative",
              fontsize=10, fontweight="bold")
ax2.legend(fontsize=8, loc="upper right", framealpha=0.8)
for sp in ax2.spines.values(): sp.set_visible(False)

# ── Row 3: Semantic cluster membership ────────────────────────────────────
ax3 = fig2.add_subplot(gs[2])
ax3.set_facecolor("#F8F6F2")
cluster_y  = objects_sorted["cluster_best"].map({0:0.5, 1:1.0, 2:1.5}).values
cluster_cl = objects_sorted["cluster_best"].map(CLUSTER_COLORS).values
for i, (cy, cc, iid) in enumerate(zip(cluster_y, cluster_cl, island_ids)):
    ax3.scatter(i, cy, s=220, color=cc, edgecolors=ISLAND_COLORS[iid],
                linewidths=2, zorder=3)
ax3.set_xticks(x)
ax3.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.5)
ax3.set_yticks([0.5, 1.0, 1.5])
ax3.set_yticklabels(["Cluster 2\nRelational","Cluster 1\nOutlier","Cluster 3\nMaterial"],
                    fontsize=8)
ax3.set_title("③ Semantic Cluster Membership\n"
              "Dot colour = semantic cluster   Border = Island",
              fontsize=10, fontweight="bold")
ax3.set_xlim(-0.5, n-0.5); ax3.set_ylim(0.2, 1.8)
for sp in ax3.spines.values(): sp.set_visible(False)

plt.savefig("step4_matrix_overview.png", dpi=180, bbox_inches="tight",
            facecolor=fig2.get_facecolor())
plt.close()
print("Saved: step4_matrix_overview.png")
print("\nStep 4 complete.")
