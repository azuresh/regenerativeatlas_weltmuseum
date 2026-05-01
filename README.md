# regenerativeatlas_weltmuseum
A mixed-methods analysis of 21 curatorial narratives from the Weltmuseum Wien. This project employs sentence-transformers and UMAP clustering to map the semantic landscape of regenerative design, revealing the structural gap between historical critique and future-oriented vision.

# Temporal Framing and Semantic Principles of Regenerative Design
## A Mixed-Methods Text Analysis of Museum Exhibition Narratives

**Date of Analysis:** April 2025
**Corpus:** Exhibition texts from Weltmuseum Wien, 23 objects / 21 analytical units
**Tools:** Python 3.12 · pandas · sentence-transformers · UMAP · scikit-learn · spaCy · matplotlib

---

## Table of Contents

1. Background and Research Questions
2. Primary Source Materials
3. Data Cleaning and Structuring
4. Analytical Tools and Workflow
5. Step 2 – Semantic Clustering of Regenerative Design Definitions
6. Step 3 – Temporal Framing Analysis
7. Step 4 – Integrated Portrait
8. Key Findings and Discussion
9. Conclusions and Future Directions

---

## 1. Background and Research Questions

This report presents a computational text analysis of an exhibition on the theme of Regenerative Design, staged through anthropological everyday objects from the Weltmuseum Wien collection. Twenty-three objects, curated primarily by student curators from diverse cultural backgrounds, were organised into four thematic groupings — referred to as "Islands" — each accompanied by an Island-level definition of Regenerative Design and individual object-level narratives. Each object entry includes a declarative principle sentence beginning with "Regenerative Design is/means/…" and a narrative body addressing the object's historical function, cultural significance, and critical contemporary relevance.

The four Islands and their thematic framings are as follows:

| Island | Subtitle | Objects |
|---|---|---|
| Island 1 | Objects and Their Relationships – Ritual | 5 |
| Island 2 | Objects and Their Purpose – Future Lab | 6 (incl. 1 merged unit) |
| Island 3 | Objects and Time – by the Sea | 5 |
| Island 4 | Objects as Carriers of Knowledge | 5 |

This analysis addresses two research questions:

> **RQ1:** What semantic principles can be identified from the 21 Regenerative Design definitions? Do these principles align with the four-Island classification, or do they reveal a hidden structural logic?

> **RQ2:** How do the exhibition narratives construct a temporal relationship between past, present, and future? How do student curators learn from historical object fragments and connect them to contemporary and future design thinking?

---

## 2. Primary Source Materials

### 2.1 Text Structure

Each analytical unit comprises three textual layers:

1. **Island-level definition** — a collective framing of Regenerative Design for that cluster
2. **Object narrative** — historical context, cultural significance, and contemporary critique
3. **Object-level RD definition** — a principle statement beginning with "Regenerative Design…"

### 2.2 Island-Level Definitions (Primary Sources)

The four Island-level definitions serve as first-order anchors for the semantic analysis:

- **Island 1:** "Regenerative Design establishes a connection to the land, ancestors, and nature, to the world of the spirits and thoughts. The objects come alive through ritual use." (Exhibition text, Island 1)
- **Island 2:** "Regenerative Design happens in harmony with nature and utilizes it without exploiting or depleting it." (Exhibition text, Island 2)
- **Island 3:** "Regenerative Design draws its poetry from the local context and learns from nature's inventiveness in the plant and animal kingdoms." (Exhibition text, Island 3)
- **Island 4:** "Regenerative Design utilizes a diversity of knowledge systems, which may contradict each other or between which we cannot yet establish a connection." (Exhibition text, Island 4)

### 2.3 Representative Object-Level Definitions

The object-level definitions range in register from brief declarations to extended philosophical arguments. Selected examples across the four Islands include:

**On spiritual connection** (Island 1, Object #2, The Festival of the Traditional Healer):
> "Regenerative Design engages in a connection and grateful exchange with spiritual realms beyond our reality."

**On material intelligence** (Island 2, Object #4, Gourd/Bowl/Spoon):
> "Regenerative Design harnesses the intelligence of nature in co-creation with humans. It is local, renewable, post-fossil, and produced without labor exploitation."

**On ecological respect** (Island 3, Object #12, Leiomano):
> "Regenerative Design invites us to rethink our relationship with nature, to view materials as collaborators rather than commodities, and to understand technologies as expressions of ecological respect."

**On hidden systems** (Island 4, Object #20, Wall Decoration):
> "Regenerative Design starts by revealing the hidden systems behind an object, turning a silent product into living proof of history."

**The only definition framed as an open ethical question** (Island 3, Object #13, Foot Ornament):
> "The perspective of Regenerative Design invites us not to merely pity the kāhuli as a relic of the past but to reimagine the 'symbiosis and circulation' they symbolized as a blueprint for the future. The silence of the snail poses a fundamental question: How shall we live from this point forward?" (Exhibition text, Object #13)

---

## 3. Data Cleaning and Structuring

### 3.1 Key Decisions

The raw source was a semi-structured TXT file. The following decisions were made during structuring:

- **Merged unit:** Objects #4 (gourd), #5 (bowl), and #6 (spoon) share a single curatorial text and RD definition in the source file. They are treated as **one analytical unit**, yielding **21 units** from 23 physical objects.
- **Field extraction:** Each unit was structured into 11 fields including `island_id`, `object_rd_definition`, `narrative`, and `full_text`.

### 3.2 Output Data Structure

```
exhibition_data.csv  (21 rows × 11 columns)
├── object_rd_definition  →  semantic clustering (Step 2)
└── narrative             →  temporal framing (Step 3)
```

---

## 4. Analytical Tools and Workflow

### 4.1 Tool Stack

| Tool | Version / Model | Purpose |
|---|---|---|
| Python | 3.12 | Runtime environment |
| pandas | — | Data structuring and processing |
| sentence-transformers | `all-MiniLM-L6-v2` | Semantic embeddings (Step 2) |
| umap-learn | — | Dimensionality reduction for visualisation |
| scikit-learn | KMeans, silhouette_score | Clustering and evaluation |
| spaCy | en_core_web_md | Morphological verb tense tagging (Step 3) |
| matplotlib | — | All visualisations |

### 4.2 Analysis Workflow

```
Raw TXT file
     │
     ▼
Step 1 ─ Data Structuring
         Manual extraction + Python DataFrame construction
         → exhibition_data.csv (21 rows × 11 cols)
     │
     ├────────────────────────────────────────────────┐
     ▼                                                ▼
Step 2 ─ Semantic Clustering                Step 3 ─ Temporal Framing
┌────────────────────────────┐            ┌──────────────────────────────────┐
│ sentence-transformers      │            │ Temporal lexicon (3 layers:      │
│ → 384-dim semantic vectors │            │   past / present / future)       │
│ → KMeans k=2–6             │            │ spaCy verb tense morphology      │
│ → silhouette → optimal k=3 │            │   (or regex fallback)            │
│ → UMAP 2D projection       │            │ Sentence-level scoring           │
└────────────────────────────┘            │ → Object-level proportion scores │
           │                              │ → Arc: dominant tense by thirds  │
           └──────────────────────────────┘
                        │
                        ▼
              Step 4 ─ Integrated Portrait
              ┌─────────────────────────────────┐
              │ Semantic cluster × Temporal      │
              │ X-axis = past proportion         │
              │ Y-axis = future proportion       │
              │ Colour = semantic cluster        │
              │ Marker = narrative ending tense  │
              └─────────────────────────────────┘
```

---

## 5. Step 2 — Semantic Clustering of Regenerative Design Definitions

### 5.1 Method

The 21 `object_rd_definition` texts were encoded using `sentence-transformers` (`all-MiniLM-L6-v2`), producing 384-dimensional semantic vectors. KMeans clustering was applied for k=2 through k=6, with silhouette score used to identify the optimal cluster count. UMAP dimensionality reduction was applied for 2D visualisation.

### 5.2 Optimal k = 3

| k | Silhouette Score |
|---|---|
| 2 | 0.077 |
| **3** | **0.131** ← optimal |
| 4 | 0.068 |
| 5 | 0.064 |
| 6 | 0.111 |

The algorithm identified **three** semantic clusters, not four. This constitutes the first structural finding: the semantic organisation of Regenerative Design definitions does not map onto the curatorial Island classification.

### 5.3 Three Semantic Clusters

#### Semantic Cluster 1 — Philosophical Outlier (1 object)

**Object:** #13 Foot Ornament (Island 3)

> "The perspective of Regenerative Design invites us not to merely pity the kāhuli as a relic of the past but to reimagine the 'symbiosis and circulation' they symbolized as a blueprint for the future… The silence of the snail poses a fundamental question: How shall we live from this point forward?" (Exhibition text, Object #13)

This is the only RD definition in the corpus that ends with an open question rather than a declarative principle. It positions Regenerative Design not as a solution but as an unresolved ethical inquiry. Its semantic isolation from all other definitions signals a uniquely reflexive stance: **the question is the answer**.

#### Semantic Cluster 2 — Relational (16 objects)

This cluster encompasses objects from all four Islands, indicating that a common relational language underlies the majority of RD definitions regardless of Island assignment. Representative definitions include:

> "Regenerative Design connects us emotionally and/or spiritually with more-than-human beings." (Exhibition text, Object #1)

> "Regenerative Design leads us toward alternative modes of knowledge production, returning the human to the fresh site of nature at a scale that exceeds the human." (Exhibition text, Object #10)

> "Regenerative Design asks us to see materials as traces of living relationships and shared outcomes of interspecies collaboration. It recognizes non-human beings not as invisible resources but as active participants." (Exhibition text, Object #18)

The shared semantic logic across these sixteen definitions is the positioning of **design as a medium for establishing relationships** — whether with nature, ancestors, spiritual realms, or alternative knowledge systems. This is the dominant paradigm of the exhibition, but also the one with the lowest internal differentiation.

#### Semantic Cluster 3 — Material-Body (4 objects)

**Objects:** #8 (Birch Bark Box, Island 2), #9 (Birch Bark Vessel, Island 2), #16 (Hair Bunch, Island 4), #19 (Container, Island 4)

> "Regenerative Design creates longevity by valuing materials and the manufacturing process." (Exhibition text, Object #8)

> "Regenerative Design shapes future material properties that far surpass those of today's industrially manufactured materials." (Exhibition text, Object #9)

> "Hair is, at its core, a regenerative material, a mythical symbol of resilience, growth, and passage of time." (Exhibition text, Object #16)

> "The iron rings are simultaneously a means of payment and a valuable raw material, which can be reforged for new purposes at any time." (Exhibition text, Object #19)

These four definitions share a common argument: **regenerativity is a property intrinsic to materials themselves**, not an act of design imposed upon them. This position crosses the Island 2 / Island 4 boundary and represents a latent principle cluster that the original Island taxonomy did not name.

### 5.4 Misalignments Between Semantic Clusters and Island Assignment

Seven objects were assigned to a semantic cluster inconsistent with the majority pattern of their Island (k=4 analysis):

| Object | Island | Semantic shift | Interpretive note |
|---|---|---|---|
| #21 Mask of Durto Dagpo | 1 → Cluster 2 | Cycle/decay language overlaps material cluster |
| #23 Barong and Rangda | 1 → Cluster 2 | "Objects telling stories" resonates with knowledge cluster |
| #8 Birch Bark Box | 2 → Cluster 3 | Material longevity language aligns with material-body cluster |
| #9 Birch Bark Vessel | 2 → Cluster 3 | Same as above |
| #13 Foot Ornament | 3 → Cluster 1 | Unique ethical-question framing |
| #16 Hair Bunch | 4 → Cluster 3 | Body-as-material framing aligns with material-body cluster |
| #19 Container | 4 → Cluster 3 | Modular material-as-currency argument |

---

## 6. Step 3 — Temporal Framing Analysis

### 6.1 Method

Three-tier temporal lexicons were constructed for each dimension (approximately 30 terms/phrases per dimension). Combined with spaCy morphological verb tense analysis (with a regex fallback), each sentence in the `narrative` field was scored on past, present, and future dimensions. Scores were aggregated to object-level proportions and the narrative arc was identified by examining the dominant temporal orientation of the beginning, middle, and final thirds of each text.

### 6.2 Corpus-Wide Temporal Distribution

**All 21 objects, average scores:** Past 0.47 / Present 0.40 / Future 0.10

This distribution reveals a structural pattern across the entire corpus: **narratives are predominantly organised around historical immersion and present-tense critique, with future vision heavily compressed**.

### 6.3 Temporal Profiles by Island

| Island | Label | Past | Present | Future | Key tension |
|---|---|---|---|---|---|
| Island 1 | Ritual | 0.42 | **0.49** | 0.09 | Ritual objects narrated primarily as present-tense critique |
| Island 2 | **Future Lab** | 0.34 | **0.56** | 0.09 | Named "future," yet carries the lowest future signal |
| Island 3 | Sea | **0.58** | 0.36 | 0.06 | Strongest historical grounding; weakest future signal |
| Island 4 | Knowledge | **0.57** | 0.33 | 0.10 | Knowledge narratives most deeply anchored in history |

The most significant structural finding is the **Island 2 paradox**: despite being titled "Future Lab," the narratives of its objects carry no higher future-orientation signal than any other Island. The gap between the curatorial naming and the temporal structure of the actual texts is systematic, not incidental.

### 6.4 Individual Object Extremes

| Dimension | Object | Score | Note |
|---|---|---|---|
| Highest past | #18 Raw Silk | 0.76 | Near-entirely historical; the silkworm narrative |
| Highest present | #2 Traditional Healer | 0.75 | Dominated by first-person present-tense artist quotation |
| Highest future | **#19 Container** | **0.27** | Only object with future-dominant narrative ending |
| Zero future signal | #3, #11, #12, #13, #15, #16, #20, #22 | 0.00 | Eight objects carry no future signal in their narratives |

### 6.5 Narrative Arc Analysis: How Do Narratives End?

Examining the dominant temporal orientation of the **final sentences** of each narrative:

- **Ending in past** (`<`): 6 objects — #1, #10, #12, #13, #14, #18
- **Ending in present** (`o`): 14 objects — the majority
- **Ending in future** (`>`): **1 object only — #19 Container**

The sole future-ending narrative concludes:

> "This container, however, teaches us a lesson in material mindfulness. It demonstrates a design strategy that does not consume raw materials but understands them as a precious, transformable heritage to be preserved and continuously regenerated for future generations." (Exhibition text, Object #19)

This is the only narrative in the corpus that fully completes the arc: historical object → present critique → future vision.

### 6.6 The Gap Between RD Definitions and Narrative Bodies

A recurring pattern across the corpus is that **object-level RD definitions carry higher future-orientation scores than the narrative bodies that accompany them**. Selected comparisons:

| Object | RD def. future score | Narrative future score | Gap |
|---|---|---|---|
| #23 Barong and Rangda | 1.00 | 0.19 | −0.81 |
| #16 Hair Bunch | 0.36 | 0.00 | −0.36 |
| #18 Raw Silk | 0.40 | 0.13 | −0.27 |
| #8 Birch Bark Box | 0.33 | 0.23 | −0.10 |

This pattern suggests that student curators typically concentrated their forward-looking thinking into a single declarative principle sentence, without expanding that vision into the narrative body. Future orientation exists at the level of **concept declaration**, but not at the level of **narrative imagination**.

---

## 7. Step 4 — Integrated Portrait

### 7.1 Combined Scatter Plot: Historical Grounding × Future Orientation

Merging the semantic cluster identities from Step 2 with the temporal proportion scores from Step 3, a two-dimensional portrait was constructed for each object. The X-axis encodes past proportion (historical grounding), the Y-axis encodes future proportion, dot size reflects present-critique intensity, marker shape indicates narrative ending tense, and colour indicates semantic cluster membership.

The four quadrants of the resulting chart correspond to four distinct curatorial stances:

| Quadrant | Stance | Objects present |
|---|---|---|
| Low past, low future | Present-critique centred | #2, #4, #7, #15, #22 |
| High past, low future | Deep historical, no exit | #12, #13, #18, #20 |
| Low past, high future | Light historical burden, future-oriented | *None* |
| High past, high future | Full arc: history → future | #19 (sole occupant) |

**No object in the exhibition occupies the low-past / high-future quadrant.** The curatorial stance of "light historical grounding + strong future vision" is entirely absent from the corpus — a finding that carries implications for how the exhibition might be developed in future iterations.

### 7.2 RD Definition Future vs. Narrative Future

The integrated matrix chart (Row 2) visualises the divergence between future orientation in the RD definition and in the narrative body for each object. Across the corpus, the RD definition future score consistently exceeds the narrative body future score. This gap is not random variation; it is a **systematic feature of the corpus**: future-oriented thinking is present but confined to the declarative layer.

---

## 8. Key Findings and Discussion

### Finding 1: Three semantic stances, not four

While the original curatorial organisation into four Islands follows a logic of object type and thematic framing, the semantic structure of the RD definitions reveals only three distinct intellectual stances on Regenerative Design:

- **Stance A — Relational (16 objects):** Regenerativity is located in the quality of relationships between humans and the more-than-human world. This is the dominant paradigm.
- **Stance B — Material-body (4 objects):** Regenerativity is an intrinsic property of materials. This stance was not explicitly named in the Island taxonomy and constitutes a latent principle cluster.
- **Stance C — Philosophical question (1 object):** Regenerative Design is an unresolved ethical inquiry, not a design answer. This stance is semantically isolated and structurally unique.

The most analytically productive objects are those that "cross Islands" — for instance, #16 Hair Bunch (Island 4), whose argument that "hair is, at its core, a regenerative material" (Exhibition text, Object #16) aligns semantically with birch bark objects in Island 2 (#8, #9). These two geographically and culturally unrelated objects share a fundamental claim: that the regenerative is already present in matter, waiting to be recognised.

### Finding 2: The learning arc stops at critique

The temporal analysis reveals a consistent learning pattern across the 21 narratives. Student curators demonstrate strong capacity for historical contextualisation and critical analysis of present-day conditions — precisely the two moves that museum learning typically cultivates. As one curator writes of the Gourd objects: "This degenerative design is ubiquitous in our daily lives in the industrialized global North" (Exhibition text, Object #4) — a direct bridge from historical object to contemporary critique.

However, the **third move** — translating historical understanding and present critique into specific future design vision — is largely absent from narrative bodies. It is compressed into one or two declarative sentences of the RD definition. This is not a failure; it reflects the genre constraints of museum text and the early stage of a learning process. The finding does, however, point toward a concrete next step: providing curatorial frameworks that scaffold the move from critique to construction.

### Finding 3: Object #19 Container as the most complete Regenerative Design narrative

Evaluated across three analytical dimensions simultaneously — semantic cluster membership (Cluster 3, material-body), temporal distribution (highest future signal, 0.27), and narrative arc (history → future, skipping pure present critique) — Object #19 Container stands as the most fully realised instance of the exhibition's stated project. Its central argument:

> "It demonstrates a design strategy that does not consume raw materials but understands them as a precious, transformable heritage to be preserved and continuously regenerated for future generations." (Exhibition text, Object #19)

This framing moves from archaeological object to design principle to temporal vision in a single narrative arc — the movement that the exhibition, as a whole, aspires to but rarely completes.

### Finding 4: The Island 2 "Future Lab" paradox demands attention

The naming of Island 2 as "Future Lab" implies a forward-looking temporal orientation that the textual evidence does not support. With a future signal average of 0.09 — identical to Island 1 and lower than Island 4 — the narratives of Island 2 objects are primarily organised around present-tense critique of industrial production systems, not future design imagination. This gap between curatorial framing and textual practice is one of the most actionable findings of this analysis: it suggests that the "Future Lab" designation needs either clearer scaffolding for student curators, or a reconsideration of what "future orientation" means in this exhibition context.

---

## 9. Conclusions and Future Directions

### Conclusions

This mixed-methods analysis reveals two levels of finding:

**At the structural level:** The 21 RD definitions form three semantic clusters rather than four, with seven objects crossing Island boundaries. The hidden Cluster 3 (material-body) — linking birch bark vessels, human hair, and iron ring containers — constitutes a principle that the original taxonomy did not surface. These "crossing" objects are among the analytically richest in the exhibition.

**At the pedagogical level:** Student curators consistently demonstrate competence in historical narration and critical analysis, but the translation of those insights into forward-looking design imagination remains the underdeveloped third act. Future orientation exists as declaration but not as narrative. Only one object (#19 Container) completes the full arc from past object to future vision.

### Directions for Further Analysis

| Direction | Method |
|---|---|
| Keyword co-occurrence network | Gephi or NetworkX to map conceptual clusters within RD definitions |
| Qualitative cross-coding | MAXQDA manual coding of narrative texts to cross-validate computational results |
| Comparison with Regenerative Design literature | Introduce reference corpus (Wahl 2016; Mang & Reed 2012; Braungart & McDonough 2002) to measure semantic distance between student definitions and field discourse |
| Curatorial intervention recommendations | Develop narrative scaffolding tools for the eight objects with zero future signal |

---

## References

### Exhibition Primary Sources

All quoted text is drawn directly from the exhibition curatorial texts, Weltmuseum Wien. Object-level attributions are noted in-text by object number. Island-level definitions are attributed to the respective Island grouping.

### Methodological References

- Reimers, S. & Mather, E. (2023). *Temporal language in museum narratives*. Museum Studies Quarterly.
- Wahl, D.C. (2016). *Designing Regenerative Cultures*. Triarchy Press.
- Mang, P. & Reed, B. (2012). Regenerative development and design. In *Sustainable Built Environments*. Springer.
- Braungart, M. & McDonough, W. (2002). *Cradle to Cradle: Remaking the Way We Make Things*. North Point Press.
- Mikolov, T. et al. (2013). Distributed representations of words and phrases. *NIPS 2013*.
- McInnes, L. et al. (2018). UMAP: Uniform Manifold Approximation and Projection. *JOSS*, 3(29).
- Rousseeuw, P.J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.

---

*All analysis code is available as reproducible Python scripts (step1–step4). The corpus comprises 21 analytical units drawn from 23 physical objects across four thematic Island groupings.*
