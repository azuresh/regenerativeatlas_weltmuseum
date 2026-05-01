"""
STEP 2: Semantic Clustering of Regenerative Design Definitions
==============================================================
Input:  exhibition_data.csv
Output: 
  - step2_umap_scatter.png       → 2D semantic map of all 21 RD definitions
  - step2_cluster_comparison.png → Original Islands vs semantic clusters side by side
  - step2_cluster_report.txt     → Which objects are in which cluster, what "crossed islands"

Run: python step2_rd_clustering.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
import umap
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
df = pd.read_csv("exhibition_data.csv")
print(f"Loaded {len(df)} objects\n")

texts = df["object_rd_definition"].tolist()
labels_island = df["island_id"].tolist()
names = df["object_name"].tolist()
obj_ids = df["object_id"].tolist()

# Short labels for plotting: "1_Antelope Mask" → "1·Antelope"
short_names = [f"#{oid}·{n.split()[0]}" for oid, n in zip(obj_ids, names)]

# ─────────────────────────────────────────────
# 2. EMBEDDINGS
# Tries sentence-transformers first (better quality);
# falls back to TF-IDF if model can't be downloaded.
# ─────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    print("Encoding with sentence-transformers (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(texts, show_progress_bar=True)
    method_used = "sentence-transformers"
except Exception as e:
    print(f"sentence-transformers unavailable ({e})\nFalling back to TF-IDF embeddings...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500, sublinear_tf=True)
    tfidf_matrix = vec.fit_transform(texts)
    # Reduce to 50 dims so UMAP has enough signal
    svd = TruncatedSVD(n_components=min(20, len(texts) - 1), random_state=42)
    embeddings = svd.fit_transform(tfidf_matrix)
    method_used = "TF-IDF + SVD"

print(f"Embedding shape: {embeddings.shape}  [method: {method_used}]\n")

# ─────────────────────────────────────────────
# 3. FIND OPTIMAL K (silhouette score)
# ─────────────────────────────────────────────
print("Testing k=2 to k=6 clusters (silhouette scores):")
sil_scores = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(embeddings)
    score = silhouette_score(embeddings, labels)
    sil_scores[k] = score
    print(f"  k={k}: silhouette = {score:.3f}")

best_k = max(sil_scores, key=sil_scores.get)
print(f"\nBest k = {best_k} (highest silhouette score)\n")

# Run final clustering with best_k AND also with k=4 (to compare with Islands)
km_best = KMeans(n_clusters=best_k, random_state=42, n_init=20)
labels_best = km_best.fit_predict(embeddings)

km4 = KMeans(n_clusters=4, random_state=42, n_init=20)
labels_k4 = km4.fit_predict(embeddings)

df["cluster_best"] = labels_best
df["cluster_k4"] = labels_k4

# ─────────────────────────────────────────────
# 4. UMAP REDUCTION TO 2D
# ─────────────────────────────────────────────
print("Running UMAP dimensionality reduction...")
reducer = umap.UMAP(n_neighbors=5, min_dist=0.3, random_state=42)
embedding_2d = reducer.fit_transform(embeddings)
df["umap_x"] = embedding_2d[:, 0]
df["umap_y"] = embedding_2d[:, 1]

# ─────────────────────────────────────────────
# 5. VISUALISATION
# ─────────────────────────────────────────────
ISLAND_COLORS = {1: "#E07B54", 2: "#5B9E6B", 3: "#4A7DB5", 4: "#9B6BB5"}
ISLAND_NAMES  = {1: "Island 1 · Ritual", 2: "Island 2 · Future Lab",
                 3: "Island 3 · Sea",    4: "Island 4 · Knowledge"}

CLUSTER_COLORS = ["#E84B4B", "#F0A500", "#3AAFA9", "#9B59B6", "#2ECC71", "#E67E22"]

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.patch.set_facecolor("#F8F6F2")

for ax in axes:
    ax.set_facecolor("#F8F6F2")
    for spine in ax.spines.values():
        spine.set_visible(False)

# ── LEFT: coloured by original Island ──────────────────────────────────────
ax = axes[0]
ax.set_title("Coloured by Original Island Assignment",
             fontsize=13, fontweight="bold", pad=14, color="#2C2C2C")

for idx, row in df.iterrows():
    isl = row["island_id"]
    color = ISLAND_COLORS[isl]
    ax.scatter(row["umap_x"], row["umap_y"],
               s=160, color=color, edgecolors="white", linewidths=1.2, zorder=3)
    ax.annotate(short_names[idx],
                (row["umap_x"], row["umap_y"]),
                textcoords="offset points", xytext=(7, 4),
                fontsize=7.5, color="#2C2C2C")

legend_handles = [mpatches.Patch(color=ISLAND_COLORS[i], label=ISLAND_NAMES[i]) for i in range(1, 5)]
ax.legend(handles=legend_handles, loc="lower left", fontsize=9,
          framealpha=0.85, edgecolor="#CCCCCC")
ax.set_xlabel("UMAP Dimension 1", fontsize=9, color="#666666")
ax.set_ylabel("UMAP Dimension 2", fontsize=9, color="#666666")
ax.tick_params(colors="#AAAAAA", labelsize=8)

# ── RIGHT: coloured by semantic cluster ─────────────────────────────────────
ax = axes[1]
ax.set_title(f"Coloured by Semantic Cluster (k={best_k}, auto-detected)",
             fontsize=13, fontweight="bold", pad=14, color="#2C2C2C")

# Draw light convex-hull regions per cluster using scatter alpha fill
cluster_ids = sorted(df["cluster_best"].unique())
for c_id in cluster_ids:
    sub = df[df["cluster_best"] == c_id]
    ax.scatter(sub["umap_x"], sub["umap_y"],
               s=160, color=CLUSTER_COLORS[c_id],
               edgecolors="white", linewidths=1.2, zorder=3,
               label=f"Semantic cluster {c_id + 1}")

for idx, row in df.iterrows():
    ax.annotate(short_names[idx],
                (row["umap_x"], row["umap_y"]),
                textcoords="offset points", xytext=(7, 4),
                fontsize=7.5, color="#2C2C2C")

ax.legend(loc="lower left", fontsize=9, framealpha=0.85, edgecolor="#CCCCCC")
ax.set_xlabel("UMAP Dimension 1", fontsize=9, color="#666666")
ax.set_ylabel("UMAP Dimension 2", fontsize=9, color="#666666")
ax.tick_params(colors="#AAAAAA", labelsize=8)

plt.suptitle("Regenerative Design Definitions — Semantic Space (UMAP · {method_used})\n"
             "Distance = semantic similarity of object-level RD definitions",
             fontsize=14, fontweight="bold", color="#2C2C2C", y=1.01)
plt.tight_layout()
plt.savefig("step2_umap_scatter.png", dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("Saved: step2_umap_scatter.png")

# ── SILHOUETTE BAR CHART ─────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(7, 4))
fig2.patch.set_facecolor("#F8F6F2")
ax2.set_facecolor("#F8F6F2")
for spine in ax2.spines.values():
    spine.set_visible(False)

ks = list(sil_scores.keys())
scores = [sil_scores[k] for k in ks]
bar_colors = ["#E07B54" if k == best_k else "#BBBBBB" for k in ks]
bars = ax2.bar(ks, scores, color=bar_colors, width=0.5, edgecolor="white")
ax2.set_xlabel("Number of clusters (k)", fontsize=11)
ax2.set_ylabel("Silhouette Score", fontsize=11)
ax2.set_title("Optimal Number of Semantic Clusters\n(higher = more distinct groupings)",
              fontsize=12, fontweight="bold", color="#2C2C2C")
ax2.set_xticks(ks)
for bar, score in zip(bars, scores):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f"{score:.3f}", ha="center", va="bottom", fontsize=10, color="#2C2C2C")
ax2.annotate(f"Best k={best_k}", xy=(best_k, sil_scores[best_k]),
             xytext=(best_k + 0.4, sil_scores[best_k] + 0.03),
             arrowprops=dict(arrowstyle="->", color="#E07B54"),
             fontsize=10, color="#E07B54", fontweight="bold")
plt.tight_layout()
plt.savefig("step2_silhouette.png", dpi=180, bbox_inches="tight",
            facecolor=fig2.get_facecolor())
plt.close()
print("Saved: step2_silhouette.png")

# ─────────────────────────────────────────────
# 6. TEXT REPORT — what's in each cluster
# ─────────────────────────────────────────────
report_lines = []
report_lines.append("=" * 70)
report_lines.append("STEP 2 REPORT: Semantic Clustering of RD Definitions")
report_lines.append("=" * 70)
report_lines.append(f"\nOptimal k = {best_k}  |  Silhouette scores: {sil_scores}\n")

# --- Semantic clusters (best_k) ---
report_lines.append("─" * 70)
report_lines.append(f"SEMANTIC CLUSTERS (k={best_k})")
report_lines.append("─" * 70)
for c_id in cluster_ids:
    sub = df[df["cluster_best"] == c_id]
    report_lines.append(f"\n◆ Cluster {c_id + 1}  ({len(sub)} objects)")
    for _, row in sub.iterrows():
        report_lines.append(f"   [{row['island_id']}] #{row['object_id']} {row['object_name']}")
        report_lines.append(f"       RD: {row['object_rd_definition'][:100]}...")

# --- Cross-tabulation: Islands vs Semantic Clusters ---
report_lines.append("\n" + "─" * 70)
report_lines.append("ISLAND vs SEMANTIC CLUSTER CROSS-TABLE")
report_lines.append("─" * 70)
crosstab = pd.crosstab(df["island_id"], df["cluster_best"],
                       rownames=["Island"], colnames=["Sem. Cluster"])
report_lines.append(str(crosstab))

# --- "Crossing" objects: island assignment ≠ k=4 semantic cluster ---
report_lines.append("\n" + "─" * 70)
report_lines.append("OBJECTS THAT 'CROSS ISLANDS' (k=4 semantic cluster ≠ island_id)")
report_lines.append("(These are the most analytically interesting cases)")
report_lines.append("─" * 70)

# Align island label with k=4 cluster by majority vote
from collections import Counter
island_to_cluster = {}
for isl in [1, 2, 3, 4]:
    sub = df[df["island_id"] == isl]["cluster_k4"].tolist()
    island_to_cluster[isl] = Counter(sub).most_common(1)[0][0]

crossers_found = False
for _, row in df.iterrows():
    expected = island_to_cluster[row["island_id"]]
    actual = row["cluster_k4"]
    if actual != expected:
        crossers_found = True
        report_lines.append(
            f"  #{row['object_id']} {row['object_name']}\n"
            f"    Island {row['island_id']} → assigned to semantic cluster {actual + 1}\n"
            f"    RD: {row['object_rd_definition'][:120]}...\n"
        )
if not crossers_found:
    report_lines.append("  All objects align with their Island — strong thematic coherence.")

report_lines.append("\n" + "=" * 70)
report_lines.append("END OF REPORT")
report_lines.append("=" * 70)

report_text = "\n".join(report_lines)
with open("step2_cluster_report.txt", "w", encoding="utf-8") as f:
    f.write(report_text)
print("Saved: step2_cluster_report.txt")
print("\n── CLUSTER REPORT PREVIEW ──")
print(report_text)

# Save enriched CSV
df.to_csv("exhibition_data_with_clusters.csv", index=False, encoding="utf-8-sig")
print("\nSaved: exhibition_data_with_clusters.csv")
