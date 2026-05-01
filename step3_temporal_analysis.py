"""
STEP 3: Temporal Framing Analysis
===================================
Research question:
  How do students connect past objects to the present and future?
  What is the temporal arc of each exhibit's narrative?

Method:
  - Uses spaCy (en_core_web_md or en_core_web_sm) when available
  - Falls back to pure Python regex + lexicon when spaCy model absent
  - Each sentence scored on: PAST / PRESENT / FUTURE
  - Per-object: proportion scores + dominant arc type
  - Narrative arc: time orientation shift through beginning / middle / end

Input:  exhibition_data.csv
Output:
  step3_heatmap.png            -- 21 objects x 3 temporal dimensions
  step3_arc_chart.png          -- stacked bar, narrative arc per object
  step3_island_averages.png    -- island-level bar chart
  step3_temporal_report.txt    -- per-object sentence-level detail
  exhibition_data_with_temporal.csv

Run: python step3_temporal_analysis.py
"""

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD spaCy (optional)
# ─────────────────────────────────────────────
USE_SPACY = False
nlp = None
try:
    import spacy
    for model in ["en_core_web_md", "en_core_web_sm", "en_core_web_trf"]:
        try:
            nlp = spacy.load(model)
            USE_SPACY = True
            print(f"spaCy loaded: {model}")
            break
        except OSError:
            continue
    if not USE_SPACY:
        print("spaCy installed but no model found -- using pure-Python fallback")
except ImportError:
    print("spaCy not installed -- using pure-Python fallback")

df = pd.read_csv("exhibition_data.csv")
print(f"Loaded {len(df)} objects\n")

# ─────────────────────────────────────────────
# 2. TEMPORAL LEXICON
# ─────────────────────────────────────────────
PAST_LEXICON = [
    "historically","ancient","centuries","century","millennia","millennium",
    "once","formerly","traditionally","tradition","ancestors","ancestral",
    "originated","history","historical","heritage","archive","memory",
    "memories","long before","for generations","generation","past",
    "disappeared","lost","vanished","forgotten","no longer","extinct",
    "extinction","faded","severed","detached","separated","oppressed",
    "colonial","colonized","extracted","exploitation",
    "used to","served as","was used","were used","had been","had long",
    "crafted","practiced","believed","represented","belonged","embodied",
    "worn","collected","acquired","produced","created","inscribed",
]

PRESENT_LEXICON = [
    "today","now","currently","contemporary","modern","still",
    "continues","remains","is used","are used","at present",
    "in today","nowadays","in our time","in the present",
    "industrial","disposable","globalized","unsustainable","degenerative",
    "plastic","fossil","outsourced","invisible","fragmented",
    "we mostly","most of our","our daily","our lives","our everyday",
    "museum","exhibit","exhibited","displayed","collection","institution",
    "in the museum","within the museum","in this context",
]

FUTURE_LEXICON = [
    "future","futures","tomorrow","next generation","generations to come",
    "blueprint","reimagine","rethink","envision","vision","imagine",
    "potential","possibility","possibilities","inspire","inspiration",
    "transform","transformation","alternative","alternatives",
    "forward","going forward","from this point","from now",
    "how shall we","how do we","what if",
    "we could","we might","could be","might be","should be","can be",
    "new beginning","new beginnings","restore","regenerate","renew",
    "learn from","learning from","teaches us","invites us","asks us",
]

def lexicon_score(text_lower, lexicon):
    return sum(1 for term in lexicon if term in text_lower)

# ─────────────────────────────────────────────
# 3. SENTENCE SPLITTER
# ─────────────────────────────────────────────
def split_sentences(text):
    if USE_SPACY and nlp:
        doc = nlp(text)
        return [s.text.strip() for s in doc.sents if len(s.text.strip()) > 15]
    else:
        raw = re.split(r'(?<=[.!?])\s+(?=[A-Z"\(])', text)
        return [s.strip() for s in raw if len(s.strip()) > 15]

# ─────────────────────────────────────────────
# 4. VERB TENSE DETECTION
# ─────────────────────────────────────────────
PAST_VERB_RE    = re.compile(r'\b(was|were|had|did|used\s+to|have\s+been|has\s+been|\w+ed)\b', re.I)
FUTURE_VERB_RE  = re.compile(r'\b(will|shall|would|could|might|should|can\s+be|will\s+be|may\s+be)\b', re.I)
PRESENT_VERB_RE = re.compile(r'\b(is|are|have|has|does|do|remains|continues?|represents?|reflects?|shows?|teaches?)\b', re.I)

def verb_tense_regex(text):
    return (len(PAST_VERB_RE.findall(text)),
            len(PRESENT_VERB_RE.findall(text)),
            len(FUTURE_VERB_RE.findall(text)))

def verb_tense_spacy(sent_doc):
    past_v = present_v = future_v = 0
    tokens = list(sent_doc)
    for i, tok in enumerate(tokens):
        if tok.pos_ in {"VERB", "AUX"}:
            tense = tok.morph.get("Tense")
            if "Past" in tense:
                past_v += 1
            elif "Pres" in tense:
                if i > 0 and tokens[i-1].lower_ in {"will","shall","'ll"}:
                    future_v += 1
                else:
                    present_v += 1
        if tok.lower_ in {"will","shall","'ll"} and tok.pos_ == "AUX":
            future_v += 1
        if tok.lower_ in {"could","might","should","would"} and tok.pos_ == "AUX":
            future_v += 0.5
    return past_v, present_v, future_v

# ─────────────────────────────────────────────
# 5. SCORE A FULL TEXT
# ─────────────────────────────────────────────
def score_text(text):
    sentences = split_sentences(text)
    if not sentences:
        return [], {"past":0.33,"present":0.33,"future":0.33}, ["neutral"]*3

    if USE_SPACY and nlp:
        doc = nlp(text)
        spacy_sents = list(doc.sents)

    sentence_scores = []
    for idx, sent_text in enumerate(sentences):
        tl = sent_text.lower()
        p_lex  = lexicon_score(tl, PAST_LEXICON)
        pr_lex = lexicon_score(tl, PRESENT_LEXICON)
        f_lex  = lexicon_score(tl, FUTURE_LEXICON)

        if USE_SPACY and nlp and idx < len(spacy_sents):
            p_v, pr_v, f_v = verb_tense_spacy(spacy_sents[idx])
        else:
            p_v, pr_v, f_v = verb_tense_regex(sent_text)

        p_score  = p_lex  * 2 + p_v
        pr_score = pr_lex * 2 + pr_v
        f_score  = f_lex  * 2 + f_v

        total = p_score + pr_score + f_score
        dominant = "neutral" if total == 0 else max(
            [("past",p_score),("present",pr_score),("future",f_score)],
            key=lambda x:x[1])[0]

        sentence_scores.append({"sentence":sent_text,
                                 "past":round(p_score,2),
                                 "present":round(pr_score,2),
                                 "future":round(f_score,2),
                                 "dominant":dominant})

    raw = {k: sum(s[k] for s in sentence_scores) for k in ["past","present","future"]}
    grand = sum(raw.values()) or 1
    totals = {k: v/grand for k,v in raw.items()}

    n = len(sentence_scores)
    thirds = [sentence_scores[:max(1,n//3)],
              sentence_scores[max(1,n//3):max(2,2*n//3)],
              sentence_scores[max(2,2*n//3):]]

    def dom_third(sents):
        agg = {"past":0,"present":0,"future":0}
        for s in sents:
            for k in agg: agg[k] += s[k]
        best = max(agg, key=agg.get)
        return best if agg[best]>0 else "neutral"

    return sentence_scores, totals, [dom_third(t) for t in thirds]

# ─────────────────────────────────────────────
# 6. RUN ON ALL 21 OBJECTS
# ─────────────────────────────────────────────
print("Analysing temporal framing...\n")
results, all_sents = [], []

for _, row in df.iterrows():
    sent_scores, totals, arc = score_text(row["narrative"])
    _, rd_totals, _           = score_text(row["object_rd_definition"])
    label = f"#{row['object_id']} {row['object_name'][:22]}"

    results.append({
        "island_id":row["island_id"], "object_id":row["object_id"],
        "object_name":row["object_name"], "label":label,
        "narr_past":round(totals["past"],3),
        "narr_present":round(totals["present"],3),
        "narr_future":round(totals["future"],3),
        "rd_past":round(rd_totals["past"],3),
        "rd_present":round(rd_totals["present"],3),
        "rd_future":round(rd_totals["future"],3),
        "arc":" -> ".join(arc),
        "arc_start":arc[0],"arc_mid":arc[1],"arc_end":arc[2],
    })
    for s in sent_scores:
        s.update({"object_id":row["object_id"],"object_name":row["object_name"],
                  "island_id":row["island_id"]})
        all_sents.append(s)

    print(f"  #{row['object_id']:>2}  {row['object_name'][:30]:<30} | "
          f"past={totals['past']:.2f}  pres={totals['present']:.2f}  "
          f"fut={totals['future']:.2f} | {' -> '.join(arc)}")

results_df = pd.DataFrame(results)

# ─────────────────────────────────────────────
# 7. VIZ A: HEATMAP
# ─────────────────────────────────────────────
ISLAND_COLORS = {1:"#E07B54",2:"#5B9E6B",3:"#4A7DB5",4:"#9B6BB5"}
ISLAND_LABELS = {1:"Island 1 · Ritual",2:"Island 2 · Future Lab",
                 3:"Island 3 · Sea",4:"Island 4 · Knowledge"}

labels     = results_df["label"].tolist()
matrix     = results_df[["narr_past","narr_present","narr_future"]].values
island_ids = results_df["island_id"].tolist()

fig, ax = plt.subplots(figsize=(10,13))
fig.patch.set_facecolor("#F8F6F2")
ax.set_facecolor("#F8F6F2")
for sp in ax.spines.values(): sp.set_visible(False)

im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.7)
ax.set_xticks([0,1,2])
ax.set_xticklabels(["PAST","PRESENT","FUTURE"], fontsize=13, fontweight="bold")
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=9)

for tick, iid in zip(ax.get_yticklabels(), island_ids):
    tick.set_color(ISLAND_COLORS[iid])
    tick.set_fontweight("bold")

for i in range(len(labels)):
    for j in range(3):
        v = matrix[i,j]
        ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                fontsize=8.5, color="white" if v>0.45 else "#333")

ax.legend(handles=[mpatches.Patch(color=ISLAND_COLORS[i],label=ISLAND_LABELS[i]) for i in range(1,5)],
          loc="upper right", bbox_to_anchor=(1.0,-0.03), ncol=2,
          fontsize=8.5, framealpha=0.9, edgecolor="#CCCCCC")
cbar = fig.colorbar(im, ax=ax, shrink=0.35, pad=0.02)
cbar.set_label("Proportion of temporal signals", fontsize=9)
cbar.ax.tick_params(labelsize=8)

ax.set_title("Temporal Framing in Exhibition Narratives\n"
             "Proportion of Past / Present / Future signals per object",
             fontsize=13, fontweight="bold", pad=16, color="#2C2C2C")
plt.tight_layout()
plt.savefig("step3_heatmap.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("\nSaved: step3_heatmap.png")

# ─────────────────────────────────────────────
# 8. VIZ B: STACKED BAR + ARC MARKER
# ─────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(15,7))
fig2.patch.set_facecolor("#F8F6F2")
ax2.set_facecolor("#F8F6F2")
for sp in ax2.spines.values(): sp.set_visible(False)

x = np.arange(len(labels)); w = 0.65
pv  = results_df["narr_past"].values
prv = results_df["narr_present"].values
fv  = results_df["narr_future"].values
tot = np.where(pv+prv+fv==0, 1, pv+prv+fv)
pn, prn, fn = pv/tot, prv/tot, fv/tot

ax2.bar(x, pn,  w, label="Past",    color="#C0392B", alpha=0.85)
ax2.bar(x, prn, w, bottom=pn,       label="Present", color="#2980B9", alpha=0.85)
ax2.bar(x, fn,  w, bottom=pn+prn,   label="Future",  color="#27AE60", alpha=0.85)

for i, iid in enumerate(island_ids):
    ax2.bar(i, 0.03, w, bottom=-0.04, color=ISLAND_COLORS[iid], alpha=0.8, zorder=5)

ARC_MARKER = {"past":"<","present":"o","future":">","neutral":"."}
ARC_COLOR  = {"past":"#C0392B","present":"#2980B9","future":"#27AE60","neutral":"#999"}
for i, row_r in results_df.iterrows():
    ae = row_r["arc_end"]
    ax2.text(i, 1.035, ARC_MARKER.get(ae,"·"), ha="center", fontsize=11,
             color=ARC_COLOR.get(ae,"#999"), fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
ax2.set_ylabel("Proportion of temporal signals", fontsize=11)
ax2.set_ylim(-0.06, 1.12)
ax2.set_title(
    "Temporal Distribution per Exhibit Narrative  (Past / Present / Future)\n"
    "Marker above bar = dominant orientation of FINAL sentences:  < past   o present   > future",
    fontsize=12, fontweight="bold", color="#2C2C2C", pad=12)

ax2.legend(
    handles=[mpatches.Patch(color="#C0392B",label="Past"),
             mpatches.Patch(color="#2980B9",label="Present"),
             mpatches.Patch(color="#27AE60",label="Future")] +
            [mpatches.Patch(color=ISLAND_COLORS[i],label=f"Island {i}") for i in range(1,5)],
    ncol=7, loc="upper left", fontsize=9, framealpha=0.85, edgecolor="#CCCCCC")
ax2.tick_params(colors="#666666")
plt.tight_layout()
plt.savefig("step3_arc_chart.png", dpi=180, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close()
print("Saved: step3_arc_chart.png")

# ─────────────────────────────────────────────
# 9. VIZ C: ISLAND AVERAGES BAR
# ─────────────────────────────────────────────
fig3, axes3 = plt.subplots(1,4,figsize=(16,4),subplot_kw=dict(polar=False))
fig3.patch.set_facecolor("#F8F6F2")
fig3.suptitle("Average Temporal Orientation by Island",
              fontsize=13, fontweight="bold", color="#2C2C2C", y=1.02)

for ax3, isl in zip(axes3,[1,2,3,4]):
    sub = results_df[results_df["island_id"]==isl]
    means = [sub["narr_past"].mean(), sub["narr_present"].mean(), sub["narr_future"].mean()]
    norm  = sum(means) or 1
    mn    = [m/norm for m in means]
    bars  = ax3.bar(["Past","Present","Future"], mn, color=ISLAND_COLORS[isl], alpha=0.8, width=0.5)
    ax3.set_facecolor("#F8F6F2")
    ax3.set_ylim(0,0.8)
    ax3.set_title(f"Island {isl}\n{['Ritual','Future Lab','Sea','Knowledge'][isl-1]}",
                  fontsize=10, fontweight="bold", color=ISLAND_COLORS[isl])
    for sp in ax3.spines.values(): sp.set_visible(False)
    ax3.tick_params(colors="#666666", labelsize=9)
    for bar,v in zip(bars,mn):
        ax3.text(bar.get_x()+bar.get_width()/2, v+0.01, f"{v:.2f}",
                 ha="center", fontsize=9, color="#333")

plt.tight_layout()
plt.savefig("step3_island_averages.png", dpi=180, bbox_inches="tight", facecolor=fig3.get_facecolor())
plt.close()
print("Saved: step3_island_averages.png")

# ─────────────────────────────────────────────
# 10. TEXT REPORT
# ─────────────────────────────────────────────
ARC_TYPE = {
    ("past","past","past"):     "Pure Historical",
    ("past","past","present"):  "Historical -> Present",
    ("past","past","future"):   "Historical -> Future (skip present)",
    ("past","present","present"): "Past-rooted -> Present Critique",
    ("past","present","future"):  "Full Arc  (Past -> Present -> Future)",
    ("present","present","future"): "Present Critique -> Future Vision",
    ("present","future","future"):  "Present -> Future-oriented",
    ("past","future","future"):     "Past -> Future (skip present critique)",
    ("future","future","future"):   "Pure Future Vision",
    ("neutral","neutral","neutral"): "Temporally Neutral",
}

lines = ["="*74,
         "STEP 3: Temporal Framing Analysis",
         f"Method: {'spaCy (' + nlp.meta['name'] + ')' if USE_SPACY else 'Pure-Python lexicon + regex'}",
         "="*74,
         "",
         "── SUMMARY TABLE ──────────────────────────────────────────────────",
         f"{'#':<4} {'Object':<30} {'Isl':<4} {'Past':>5} {'Pres':>5} {'Fut':>5}  Arc type",
         "─"*74]

for _, row in results_df.iterrows():
    key = (row["arc_start"], row["arc_mid"], row["arc_end"])
    at  = ARC_TYPE.get(key, f"Other: {row['arc']}")
    lines.append(f"#{row['object_id']:<3} {row['object_name'][:29]:<30} [{row['island_id']}]  "
                 f"{row['narr_past']:>5.2f} {row['narr_present']:>5.2f} {row['narr_future']:>5.2f}  {at}")

lines += ["", "── PER-ISLAND AVERAGES ─────────────────────────────────────────────"]
for isl in [1,2,3,4]:
    sub = results_df[results_df["island_id"]==isl]
    lines.append(f"  Island {isl} ({['Ritual','Future Lab','Sea','Knowledge'][isl-1]}): "
                 f"past={sub['narr_past'].mean():.2f}  "
                 f"present={sub['narr_present'].mean():.2f}  "
                 f"future={sub['narr_future'].mean():.2f}")

lines += ["", "── NOTABLE OBJECTS ─────────────────────────────────────────────────"]
for col,lbl in [("narr_past","Most PAST"),("narr_present","Most PRESENT"),("narr_future","Most FUTURE")]:
    r = results_df.loc[results_df[col].idxmax()]
    lines.append(f"  {lbl}: #{r['object_id']} {r['object_name']}  ({r[col]:.2f})")

full_arc = results_df[(results_df["arc_start"]=="past")&
                       (results_df["arc_mid"]=="present")&
                       (results_df["arc_end"]=="future")]
lines.append(f"\n  Full arc (past->present->future): {len(full_arc)} object(s)")
for _, r in full_arc.iterrows():
    lines.append(f"    #{r['object_id']} {r['object_name']}")

lines += ["", "", "="*74, "PER-OBJECT SENTENCE BREAKDOWN", "="*74]

for _, row in results_df.iterrows():
    key = (row["arc_start"], row["arc_mid"], row["arc_end"])
    lines += [f"",
              f"# {row['object_id']} {row['object_name']}  [Island {row['island_id']}]",
              f"  Narrative:     past={row['narr_past']:.2f}  present={row['narr_present']:.2f}  future={row['narr_future']:.2f}",
              f"  RD definition: past={row['rd_past']:.2f}  present={row['rd_present']:.2f}  future={row['rd_future']:.2f}",
              f"  Arc type: {ARC_TYPE.get(key, row['arc'])}", ""]
    for s in [s for s in all_sents if s["object_id"]==row["object_id"]]:
        dom  = s["dominant"].upper()
        flag = {"PAST":"<","PRESENT":"o","FUTURE":">","NEUTRAL":" "}.get(dom," ")
        lines.append(f"  {flag} [{dom:>7}]  {s['sentence'][:92]}")

lines += ["", "="*74, "END OF REPORT"]

with open("step3_temporal_report.txt","w",encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Saved: step3_temporal_report.txt")

results_df.to_csv("exhibition_data_with_temporal.csv", index=False, encoding="utf-8-sig")
print("Saved: exhibition_data_with_temporal.csv")
print("\nStep 3 complete.")
