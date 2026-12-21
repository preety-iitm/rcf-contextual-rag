# rcf-contextual-rag

**Contextual RAG-Based Scientific Literature Intelligence System** for **Biomass Valorization**, **Lignin Depolymerization**, and **Reductive Catalytic Fractionation (RCF)**.

Built with **custom Python + Pydantic v2** (no LangChain, no LlamaIndex), this system turns a folder of peer-reviewed catalysis PDFs into:
1. A **searchable, citation-verified research assistant** that distinguishes **Conventional RAG** from **Contextual RAG** side by side.
2. A **structured, run-by-run experimental database** (`experiments.csv` / `experiments.jsonl`) covering **278 experimental runs** across **27 peer-reviewed papers**—with exact units, yield bases, and verbatim source quotes.

> **New to AI / RAG?** Jump to [Why This Exists (A Chemical Engineer's View)](#why-this-exists-a-chemical-engineers-view) and [How the Process Works — Step by Step](#how-the-process-works--step-by-step). Every technical term is explained in plain scientific language alongside the underlying engineering details.

---

## Contents

- [Why This Exists (A Chemical Engineer's View)](#why-this-exists-a-chemical-engineers-view)
- [Key Highlights (27-Paper Live Corpus)](#key-highlights-27-paper-live-corpus)
- [How the Process Works — Step by Step](#how-the-process-works--step-by-step)
- [Worked Example: Why Context Matters (Brienza et al., 2023)](#worked-example-why-context-matters-brienza-et-al-2023)
- [The 6-Category Experimental Schema](#the-6-category-experimental-schema)
- [Non-Negotiable Scientific Integrity Rules](#non-negotiable-scientific-integrity-rules)
- [Evaluation Benchmark (Conventional vs. Contextual RAG)](#evaluation-benchmark-conventional-vs-contextual-rag)
- [Technology Stack & Free-Tier LLM Router](#technology-stack--free-tier-llm-router)
- [Using the 4-Tab Streamlit Research App](#using-the-4-tab-streamlit-research-app)
- [Quickstart](#quickstart)
- [Repository Structure](#repository-structure)
- [Complete 27-Paper Literature Catalog](#complete-27-paper-literature-catalog)
- [Implemented POC Functionality vs. Proposed Future Enhancements](#implemented-poc-functionality-vs-proposed-future-enhancements)

---

## Why This Exists (A Chemical Engineer's View)

When comparing RCF papers across the literature, a researcher normally spends days cross-checking PDFs: flipping from **Table 2** on page 6 back to **Experimental Methods** on page 12 to find the reactor volume, stirring speed, catalyst loading, and how *"wt% yield"* was actually defined.

If you paste those papers into a **standard AI chatbot (Conventional RAG)**, it slices each PDF into isolated paragraphs and retrieves whichever snippets look textually similar to your question. In catalysis and biomass valorization, that breaks in **five predictable ways**:

| Common Failure in Standard AI Tools | Real RCF Example | How `rcf-contextual-rag` Fixes It |
| :--- | :--- | :--- |
| **1. Missing Methods Context in Tables** | Table 1 lists Gas, Pressure, Time, and Yields—it never repeats `300 mL Parr reactor`, `750 rpm`, or `2 mm` particle size (those sit on p. 12). | Extracts a **`PaperMethodsCard`** first and stamps those shared study conditions onto every table/chunk. |
| **2. Yield-Basis Conflation** | One paper reports `25 wt% on Klason lignin`, another `25 wt% on initial AIL`, and a third `12 wt% on dry biomass`—all labeled simply `Yield [wt%]`. | Captures and displays **`yield_basis`** and **`selectivity_basis`** verbatim next to every number and warns before comparing different bases. |
| **3. Unit Mismatches Across Labs** | Paper A says `30 bar` and `180 min`; Paper B says `3.0 MPa` and `3.0 h`. A literal search misses half the data. | Deterministic unit normalization converts `bar`/`atm`/`psi` → **`MPa`**, `min` → **`h`**, and `K` → **`°C`**, while keeping the original `*_raw` string intact. |
| **4. Negation Traps (`H₂` vs. `H₂-Free`)** | Standard search treats `"H₂"` and `"H₂-free (N₂)"` as almost identical words and mixes external-H₂ runs into H₂-free answers. | Combines keyword-exact **BM25**, metadata filters (`pretreatment_applied`, `active_metal`, `reactor_type`), and explicit `N₂`/`Ar`/`He`/`autogenous` = H₂-free rules. |
| **5. Cross-Experiment Bleeding** | When one paragraph compares `MeOH`, `EtOH`, and `iPrOH`, chatbots often pair `EtOH`'s lignin oil yield with `MeOH`'s monomer yield. | Extracts **one independent record per experimental run** (`EXP_001`, `EXP_002`, …) so a catalyst or solvent from Run A is never paired with the yield of Run B. |

> **Analogy:** Standard RAG is like handing a colleague a torn-out row of a lab notebook table with no column headers, no units footnote, and no Experimental section. **Contextual RAG** hands them the exact row **with its table caption, footnote, linked Experimental Methods sheet, and a permanent Run ID (`EXP_ID`)**.

---

## Key Highlights (27-Paper Live Corpus)

- **Literature Ingested (Local IBM Docling + PyMuPDF):** **27 peer-reviewed papers** (2016–2023 across ACS, Wiley *ChemSusChem*, RSC, Elsevier, *Nature Commun.*, *JACS Au*), **292 pages**, **51 tables**, **454 figures**, **1,295 tracked chunks** (`0` missing DOIs, `0` Docling fallbacks).
- **Dual Local Disk Qdrant Indexes (`data/qdrant_db`, no Docker):**
  - `rcf_conventional`: **1,295 raw dense-only chunks** (standard RAG baseline)
  - `rcf_contextual`: **1,295 compact-prefix (`≤65` tokens) + Table-First enriched chunks** with dense + chemistry-aware BM25 sparse vectors and 10 filterable metadata fields (`paper_id`, `doi`, `section`, `feedstock_name`, `pretreatment_applied`, `active_metal`, `catalyst_name`, `reactor_type`, `yield_basis`, `experiment_ids`).
- **Two-Pass Structured Extraction (Module 6):** **27/27 `PaperMethodsCard`s** + **278 grounded `ExperimentRecord` rows** across 17 table-bearing papers (`40` feedstocks, `16` active metals, `15` reactor types; `278/278` grounded, `0` missing DOIs/pages/`source_element`/`verbatim_evidence`).
- **Evidence-Grounded QA (`v2_structured_hybrid`):** Automatically detects when you ask about a specific paper (author+year or DOI), scopes retrieval to that paper, guarantees **Table (`≥2`) + Experimental Methods (`≥1`)** chunks in context, and injects the matching `PaperMethodsCard` + sorted `ExperimentRecord` table (Contextual RAG only—Conventional RAG stays strictly chunk-only for a fair comparison).

---

## How the Process Works — Step by Step

```mermaid
flowchart LR
    PDF["27 Scientific PDFs (data/raw_papers/)"] --> M1["Step 1: PDF Ingestion (Docling TableFormer + PyMuPDF Metadata)"]
    M1 --> M2["Step 2: Scientific Chunking (Sections, Captions & Footnotes Linked)"]
    M2 --> M3["Step 3: Conventional RAG (Raw Dense-Only Qdrant: rcf_conventional)"]
    M2 --> M4["Step 4: Contextual RAG (Compact Prefix <=65 tok + Table-First + Hybrid BM25)"]
    M1 --> M6["Step 5: Two-Pass Extraction (MethodsCard + Per-Run EXP_IDs -> CSV/JSONL)"]
    M6 --> M4
    M4 --> M5["Step 6: v2_structured_hybrid QA (Auto Paper Scope + Tables + MethodsCard)"]
    M6 --> M5
    M3 --> M7["Step 7: Evaluation Benchmark (Conventional vs. Contextual)"]
    M5 --> M7
    M5 --> M8["Step 8: 4-Tab Streamlit App (Q&A, Dataset, Inspector, Eval)"]
    M6 --> M8
    M7 --> M8
```

Here is what happens behind the scenes from raw PDF to verified answer:

### Step 1 — Reading Scientific PDFs Properly (`src/ingestion/pdf_parser.py`)
Scientific papers use two-column layouts, dense tables, subscripts, and footnotes that break simple PDF text extractors.
- **IBM Docling** (`do_ocr=False`, `do_table_structure=True`) reconstructs multi-column reading order, section hierarchy, figure/table captions, and converts tables into clean Markdown grids.
- **PyMuPDF** quickly extracts metadata (title, DOI, publication year), checks for scanned PDFs, and acts as a safety fallback.
- Publisher cover pages (e.g., Wiley *ChemSusChem* cover page 1) are automatically skipped so they don't pollute search results.

### Step 2 — Chemistry-Safe Chunking (`src/preprocessing/chunker.py`)
Before AI can search a paper, the text must be split into bite-sized pieces ("chunks"):
- **Canonical Section Labeling:** Tags each chunk as `Abstract`, `Introduction`, `Experimental Methods`, `Results & Discussion`, `Conclusions`, or `Supporting Information`. (For example, *"3.2 Catalyst Characterization after Reaction"* stays in `Results & Discussion`, not `Experimental Methods`.)
- **Chemistry-Safe Cleaning:** Cleans PDF glitches (`&lt;3 wt%` → `<3 wt%`, broken line-wrap hyphens) while always saving the untouched **`verbatim_text`** for auditability.
- **Experiment-Safe Table Splitting:** Large tables are never cut mid-row. If a table must split, it splits strictly between complete data rows and **repeats the caption, column headers, and footnotes** on every piece.

### Step 3 — Two-Pass Structured Data Extraction (`src/extraction/`)
Instead of asking an AI to read an entire paper at once and guess numbers, extraction runs in **two structured passes**:
- **Pass 1 (`PaperMethodsCard`):** Reads the paper's *Experimental / Materials & Methods* section once to capture study-wide defaults: biomass composition (Klason lignin, cellulose, hemicellulose, S/G ratio), milling/pretreatment, catalyst synthesis, reactor type & volume, stirring speed (e.g., `750 rpm`), baseline solvent/pressure/time, and **yield calculation formulas**.
- **Pass 2 (`ExperimentRecord` per run):** Reads every table **together with its caption and footnotes** and creates one independent record per row (`<paper_id>_EXP_001`, `_EXP_002`, …). Shared defaults from Pass 1 fill in `"Not Reported"` gaps *only* when the Methods section explicitly applies—**never overwriting table-specific values**.
- **Unit Normalization (`src/extraction/normalizer.py`):** Converts pressure (`bar`, `atm`, `psi` → `MPa`), time (`min` → `h`), and temperature (`K` → `°C`) using deterministic Python math (zero LLM guesswork), while preserving the original reported string (`*_raw`) and exact `yield_basis` / `selectivity_basis`.

### Step 4 — Building Two Search Indexes: Conventional vs. Contextual (`src/contextual/`, `src/retrieval/`)
Both indexes live locally on disk in **Qdrant** (`data/qdrant_db`, no Docker needed) using the exact same 1,295 chunks:
- **`rcf_conventional` (Baseline):** Stores raw chunk text as dense vectors (`Qwen/Qwen3-Embedding-0.6B`). Mimics a standard off-the-shelf RAG setup.
- **`rcf_contextual` (Upgraded):**
  - Prepends a **compact 1-line header (`≤65` tokens)** instead of long boilerplate prose so chunks from the same paper stay distinct in search space:
    `[Author Year | Section/Table | Feedstock | Catalyst | Conditions (T, P, Solvent, Time) | Yield Basis | EXP_IDs]`
  - Uses **Table-First ordering** for every table chunk so tables rank at the top of yield queries:
    1. Exact Table number + full Table caption
    2. Compact 1-line context prefix (including linked Methods reactor/conditions + `EXP_IDs`)
    3. Column headers + table rows + table footnotes
  - Combines **dense semantic search** with **chemistry-aware sparse BM25** (which preserves exact tokens like `MoS2`, `iPrOH`, `H3PO4`, `N2`, `Ru/C`) and stores all 6-category metadata fields for exact filtering.
  - Enforces a **Same-Experiment Guardrail**: if a paragraph compares multiple catalysts or conditions, the prefix lists them as a comparison set rather than binding one yield to one catalyst.

### Step 5 — Answering Questions with Proof (`src/rag/qa_pipeline.py`)
When you ask a question in **Contextual RAG (`v2_structured_hybrid`)** mode:
1. **Auto Paper Detection:** If your question mentions a paper (e.g., *"Brienza 2023"* or `10.1002/cssc.202300103`), the retriever automatically filters Qdrant to that paper instead of leaking unrelated papers into the top 5 results.
2. **Hybrid Search + Reranking:** Merges semantic (`Qwen3-Embedding-0.6B` with `prompt_name="query"`) + exact keyword (`BM25`) matches via Reciprocal Rank Fusion (RRF), then reranks the top 12 candidates with a lightweight local cross-encoder (**FlashRank** `ms-marco-MiniLM-L-12-v2`).
3. **Guaranteed Table & Methods Slots:** For paper-scoped yield/condition/superlative questions (*"highest"*, *"best"*, *"compare"*), guarantees at least **2 table chunks** and **1 Experimental Methods chunk** in the retrieved set.
4. **Structured Context Injection:** Passes the retrieved chunks **plus** the matching `[STRUCTURED METHODS CARD]` and `[STRUCTURED EXPERIMENT RECORDS]` table (sorted by monomer yield descending) into the LLM.
5. **Citation-Enforced Synthesis:** Every number must cite `[Paper Title / Author Year, DOI, p. X, Table/Fig Y, Entry Z, EXP_ID]`, separate **reported values** from **inferred interpretations**, treat `N₂`/`Ar`/`He`/`autogenous` as H₂-free, and flag differing `yield_basis` definitions.

> **Repeat-query speed:** Every LLM response is cached locally in `data/llm_cache.sqlite` so repeating the same query is nearly instant without using any API quota.

---

## Worked Example: Why Context Matters (Brienza et al., 2023)

**Question:** *"In Brienza et al. (2023), what are the reaction conditions, reactor volume, stirring speed, catalyst loading, and highest phenolic monomer yield obtained under H₂-free conditions?"*

| Aspect | Conventional RAG (Raw Chunks Only) | Contextual RAG (`v2_structured_hybrid`) |
| :--- | :--- | :--- |
| **Chunks Retrieved (`Top-K = 5`)** | 3 of 5 chunks from **wrong papers**; `0` tables, `0` Methods sections | **5 of 5** chunks from Brienza (2023): **2 tables** (p. 9, p. 3) + **Methods** (p. 12) + prose |
| **Winning Solvent & Run** | Returned **`120 mL methanol`** (missed the actual best run) | Exact best H₂-free run: **`120 mL ethanol (EtOH)`** (**`EXP_018`**, Table 2, Entry 6, p. 6) |
| **Reactor / Conditions** | Incomplete or missing stirring speed | **`300 mL Parr batch reactor`**, **`750 rpm`**, **`0.3 g` of `5 wt% Ru/C` (`10 wt%` cat/biomass)**, **`250 °C`**, **`30 bar N₂` (`3.0 MPa`)**, **`6.0 h`** |
| **Yield & Basis** | Missing `EXP_ID` | **`19.9 ± 1.5 wt%`** phenolic monomers, **`124 ± 4 wt%`** lignin oil (**`wt% initial AIL`**) |
| **Traceability** | `EXP_ID: Not Reported` | Full citation: Table 2 Entry 6 (p. 6) + Experimental Section (p. 12) + `EXP_018` |
| **End-to-End Latency** | — | **`6.48 s`** (`retrieve=0.63s`, `rerank=2.23s`, `llm=3.50s` via `gemini-3.5-flash-lite`) |

---

## The 6-Category Experimental Schema

Every extracted row in [`data/extracted/experiments.jsonl`](data/extracted/experiments.jsonl) and [`data/extracted/experiments_dataset.csv`](data/extracted/experiments_dataset.csv) follows a strict Pydantic v2 schema (`src/schemas/experiment.py`) with a unique `experiment_id` (`<paper_id>_EXP_001`, …):

| Category | Key Fields Captured | ChemE Notes |
| :--- | :--- | :--- |
| **1. Biomass Feedstock** | `feedstock_name`, `feedstock_class` (`Hardwood`/`Softwood`/`Herbaceous`), `particle_size`, `lignin_content_wt_pct`, `cellulose_wt_pct`, `hemicellulose_wt_pct`, `s_g_ratio` | Keeps exact reported lignin assay notes (`composition_notes`). |
| **2. Pretreatment** | `pretreatment_applied` (`bool`), `technique`, `solvent_or_chemical`, `temperature_c`, `duration_h`, `severity_factor`, `pretreatment_delignification_pct` | Explicitly separates native milled/sieved lignin-first RCF from chemical/organosolv/microwave pretreatment. |
| **3. Catalyst Properties** | `catalyst_name`, `active_metal`, `catalyst_type`, `support_material`, `metal_loading_wt_pct`, `acid_cocatalyst_or_additive`, `preparation_method` | Preserves raw metal loading (`*_raw`) alongside numeric `wt%`. |
| **4. Reaction Conditions** | `temperature_c` (+ raw), `gas_atmosphere`, `pressure_mpa` (+ raw), `hydrogen_donor`, `solvent_composition`, `reaction_time_h` (+ raw), `catalyst_to_biomass_ratio` | `30 bar → 3.0 MPa`, `180 min → 3.0 h`, `523 K → 249.85 °C`. |
| **5. Reactor Configuration** | `reactor_type`, `operating_mode` (`Batch`/`Semi-batch`/`Continuous`), `reactor_volume_ml` (+ raw), `stirring_speed` (via `PaperMethodsCard`) | Distinguishes Parr batch autoclaves from flow-through and microwave reactors. |
| **6. Experimental Outcomes** | `lignin_oil_yield_raw/val`, `monomer_yield_raw/val`, **`yield_basis`**, `product_selectivity_raw`, **`selectivity_basis`**, `lignin_conversion_pct`, `delignification_pct`, `carbohydrate_retention`, `product_distribution` | Basis is mandatory wherever reported; incompatible bases are never silently merged. |
| **Provenance** | `paper_id`, `paper_title`, `doi`, `year`, `section`, `page_number`, `source_element`, `methods_cross_ref`, `verbatim_evidence` | All **278/278** extracted rows carry verified DOI, page, source element, and verbatim quote. |

---

## Non-Negotiable Scientific Integrity Rules

1. **Zero invented values:** Any unreported parameter is explicitly recorded as `"Not Reported"` (strings) or `null` (numbers).
2. **One row per experimental run:** Separate runs, conditions, or cross-table replicates from the same paper are never collapsed into a single row.
3. **Preserve exact units & calculation basis:** Every yield and selectivity number carries its verbatim unit and basis (`wt% initial AIL` vs. `wt% Klason lignin` vs. `wt% dry biomass` vs. `mol%` vs. `GC peak-area %`).
4. **Full traceability:** Every extracted record and RAG answer retains `paper_id`, `DOI`, `page_number`, `table/figure ref`, `EXP_ID`, and verbatim supporting text.
5. **Fact vs. interpretation:** Reported experimental data are clearly separated from inferred trends, and missing or conflicting findings are explicitly flagged.

---

## Evaluation Benchmark (Conventional vs. Contextual RAG)

Results from [`data/eval/evaluation_report.md`](data/eval/evaluation_report.md) on the **27-paper corpus** (`10` multi-paper domain questions, `Top-K = 5`, upgraded `v2_structured_hybrid` retrieval):

| Metric | Plain-Language Meaning | Conventional RAG | Contextual RAG | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `context_preservation` | Do retrieved chunks keep feedstock + catalyst + conditions + outcome linked? | `0.5250` | **`0.8250`** | **`+0.3000`** |
| `experiment_link_accuracy` | Are numbers tied to their exact `EXP_ID` run? | `0.0000` | **`0.9000`** | **`+0.9000`** |
| `citation_accuracy` | Do cited Paper IDs, DOIs, and pages actually exist in retrieved evidence? | **`1.0000`** | `0.9375` | `-0.0625` |
| `retrieval_precision_at_k` | Fraction of top-5 retrieved chunks from expected source papers | `0.0600` | **`0.1200`** | **`+0.0600`** |
| `retrieval_recall_at_k` | Fraction of expected source papers found in top-5 | `0.3000` | **`0.4250`** | **`+0.1250`** |
| `retrieval_relevance` | Do retrieved chunks directly address the question (0–1)? | `0.1800` | **`0.2725`** | **`+0.0925`** |
| `numerical_extraction_accuracy` | Do reported numbers, units, and bases match ground truth? | `0.7794` | **`0.9706`** | **`+0.1912`** |
| `faithfulness` | Absence of hallucinated values / ungrounded claims (0–1) | `0.9007` | **`0.9649`** | **`+0.0641`** |
| `complete_experimental_context` | Fraction of expected experimental elements present in answer | `0.9333` | **`1.0000`** | **`+0.0667`** |
| `avg_latency_s` | Average end-to-end query latency (seconds, CPU + free-tier LLM) | `53.83` | `94.91` | `+41.08` |

> **Why did Contextual RAG jump so dramatically?** With **`v2_structured_hybrid`** active (auto paper scoping + guaranteed Table/Methods slots + `PaperMethodsCard` / `ExperimentRecord` injection), Contextual RAG outperformed Conventional RAG on **8 out of 9 quality metrics**, reaching **`97.1%` numerical extraction accuracy**, **`100%` complete experimental context**, and **`90%` exact `EXP_ID` run linkage** (up from `0%`). The higher average latency reflects `qwen/qwen4-35b-a3b` thinking-token timeouts before failing over to `gemini-3.5-flash-lite`; direct `gemini-3.5-flash-lite` queries complete in ~**`6.5 s`**.

---

## Technology Stack & Free-Tier LLM Router

| Layer | Tool / Model | What It Does |
| :--- | :--- | :--- |
| **PDF Parsing** | IBM `docling` (`do_ocr=False`, `do_table_structure=True`) + `pymupdf` | Converts multi-column PDFs and complex tables into structured JSON/Markdown. |
| **Vector Database** | **Qdrant** (local disk `./data/qdrant_db`, no Docker) | Stores searchable vectors + exact metadata filters on your laptop. |
| **Embeddings** | Local `Qwen/Qwen3-Embedding-0.6B` (`dim=1024`, `float32` CPU, `prompt_name="query"`) | Turns text/tables into meaning vectors locally—zero embedding API cost. |
| **Keyword Search** | Persisted chemistry-aware **BM25** | Matches exact formulas (`MoS2`, `iPrOH`, `H3PO4`, `N2`, `Ru/C`) fused via RRF. |
| **Reranker** | Local **FlashRank** (`ms-marco-MiniLM-L-12-v2`, `top_n=12` on CPU) | Fast second-pass scorer that pushes the most relevant chunks to the top. |
| **Validation & Data** | **Pydantic v2** + **Pandas** + **PyArrow** + **Altair** | Enforces strict schemas, unit normalization, and CSV/JSONL exports. |
| **Web Interface** | **Streamlit** | 4-tab interactive research dashboard with cached models. |

**LLM Layer — 100% Free Tier (No Groq) with Local SQLite Cache (`data/llm_cache.sqlite`):**
All models use the standard OpenAI-compatible SDK with automatic `0`-retry failover on HTTP `402`/`404`/`429`, `<think>...</think>` stripping, and automatic omission of sampling parameters on `gemini-helium`. Default failover order (**NVIDIA NIM first**):
1. `nvidia_primary` (`moonshotai/kimi-k3.1-pro`)
2. `nvidia_secondary` (`z-ai/glm-5.3-flash`)
3. `nvidia_fallback` (`qwen/qwen4-35b-a3b`)
4. `openrouter_nemotron` (`nvidia/nemotron-3-ultra-550b-a55b:free`)
5. `gemini_lite` (`gemini-3.5-flash-lite`) → `gemini_fast` (`gemini-3.8-flash`) → `gemini_helium` → `gemini_hydrogen` (`gemini-4-hydrogen`)

*(You can override the automatic chain in the Streamlit sidebar to compare any individual model directly.)*

---

## Using the 4-Tab Streamlit Research App

Launch the app locally (see [Quickstart](#quickstart)) to explore four interactive tabs:

- **Tab 1 — Interactive Q&A & Side-by-Side RAG Tester:** Compare **Contextual RAG**, **Conventional RAG**, or **Side-by-Side Comparison** (run sequentially with a 2 s cooldown to avoid free-tier burst limits). Use the **left sidebar** to choose your **LLM model / auto-failover chain**, **5 main sample queries**, a separate **10 Failure Scenarios (`C1`–`C10`) dropdown** specifically designed to break Conventional RAG, and **6-category metadata filters** (feedstock, active metal, catalyst, pretreatment, reactor, paper). Expand the **Inspect Evidence & Contextual Enrichment** drawer below any answer to see `contextual_prefix` vs. `raw_text`, exact `EXP_ID` records, and stage timings (`Retrieve • Rerank • LLM • Provider • Cache`).
- **Tab 2 — Experiment-Level Structured Dataset Explorer:** Filter all **278 extracted runs** across the 6 categories, toggle **Raw Reported Units** (`30 bar`, `180 min`) vs. **Normalized Units** (`3.0 MPa`, `3.0 h`), view basis-safe Altair charts (Monomer Yield vs. Temperature, Delignification vs. Monomer Yield), and export CSV or JSONL.
- **Tab 3 — Paper & Experiment Inspector (Traceability Audit):** Select any of the 27 papers to inspect its extracted **`PaperMethodsCard`** alongside every individual **`EXP_001 ... EXP_NNN`** record and its **`verbatim_evidence`** quote—making it easy for a domain expert to audit accuracy by eye.
- **Tab 4 — Evaluation Dashboard:** Visualizes KPI cards and per-question breakdowns from [`data/eval/`](data/eval/).

---

## Quickstart

```powershell
git clone https://github.com/preety-iitm/rcf-contextual-rag.git
cd rcf-contextual-rag
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Add your free-tier API keys to .env (NVIDIA_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY)
```

> **Note on raw PDFs:** Copyrighted publisher PDFs are excluded from version control via `.gitignore` (`data/raw_papers/*.pdf`). You can download any of the 27 papers using the DOI links in the catalog below (or [`data/paper_catalog.csv`](data/paper_catalog.csv)) and drop them into `data/raw_papers/`.
> **Note:** The pre-extracted dataset (`data/extracted/`), evaluation reports (`data/eval/`), and paper catalog (`data/paper_catalog.csv`) are already included in this repo, so you can explore Tabs 2–4 immediately after installing dependencies.

```powershell
# 1. Verify configured free-tier LLM providers
python scripts/check_llm_providers.py

# 2. Ingest PDFs (Docling + PyMuPDF)
python scripts/run_ingestion.py --max-papers 27

# 3. Preprocess & chunk
python -m src.preprocessing.chunker --input data/parsed --output-dir data/chunks

# 4. Extract 6-category datasets, rebuild both Qdrant indexes & run Module 7 eval
python scripts/scale_27_papers.py --stage extract
python scripts/scale_27_papers.py --stage index --batch-size 16
python scripts/scale_27_papers.py --stage eval

# 5. Launch 4-tab Streamlit UI (http://127.0.0.1:8501)
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
rcf-contextual-rag/
├── PROJECT_CONTEXT.md          # Architecture & milestone log
├── README.md                   # Detailed ChemE + GenAI documentation & 27-paper catalog
├── requirements.txt            # Pinned dependencies (Windows-safe torch<2.10)
├── .env.example                # Safe placeholder env template (no real keys)
├── data/
│   ├── paper_catalog.csv       # Complete 27-paper metadata + DOI catalog
│   ├── extracted/              # 27 PaperMethodsCards + 278 ExperimentRecords (.jsonl/.csv)
│   └── eval/                   # Ground-truth benchmarks + evaluation reports (.json/.csv/.md)
├── src/
│   ├── config.py               # Pydantic Settings v2 & path management
│   ├── schemas/                # document, chunk, 6-category experiment, evaluation schemas
│   ├── llm/client.py           # Free-tier NVIDIA NIM -> OpenRouter -> Gemini router + SQLite cache
│   ├── ingestion/pdf_parser.py # Docling + PyMuPDF parser
│   ├── preprocessing/chunker.py# Section classifier, caption/footnote linker, chunker
│   ├── contextual/contextualizer.py # Compact <=65-tok prefix + Table-First enrichment
│   ├── retrieval/              # Qwen3-Embedding-0.6B + BM25 + Qdrant + FlashRank
│   ├── rag/                    # Conventional baseline + v2_structured_hybrid Contextual QA
│   ├── extraction/             # Two-pass extractor + deterministic unit normalizer
│   └── evaluation/benchmark.py # Evaluation metrics & report writer
├── scripts/                    # CLI runners (ingestion, indexing, scaling, provider ping, eval)
├── app/streamlit_app.py        # 4-tab Streamlit Research Demo
└── tests/                      # Pytest unit & smoke tests
```

---

## Complete 27-Paper Literature Catalog

Full structured CSV: [`data/paper_catalog.csv`](data/paper_catalog.csv)

| # | Year | Title | DOI | Pages | Tables | Extracted Runs |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1 | 2016 | Reductive Catalytic Fractionation of Corn Stover Lignin | [10.1021/acssuschemeng.6b01858](https://doi.org/10.1021/acssuschemeng.6b01858) | 11 | 1 | 10 |
| 2 | 2019 | Task‐Specific Catalyst Development for Lignin‐First Biorefinery toward Hemicellulose Retention or Feedstock Extension | [10.1002/cssc.201802130](https://doi.org/10.1002/cssc.201802130) | 12 | 4 | 13 |
| 3 | 2017 | Lignin-first depolymerization of native corn stover with an unsupported MoS2 catalyst | [10.1039/C7RA11947J](https://doi.org/10.1039/C7RA11947J) | 10 | 4 | 15 |
| 4 | 2019 | Fragmentation of Woody Lignocellulose into Primary Monolignols and Their Derivatives | [10.1021/acssuschemeng.8b04032](https://doi.org/10.1021/acssuschemeng.8b04032) | 9 | 1 | 0 |
| 5 | 2019 | Catalytic Conversion of Lignin in Woody Biomass into Phenolic Monomers in Methanol/Water Mixtures without External Hydrogen | [10.1021/acssuschemeng.9b01497](https://doi.org/10.1021/acssuschemeng.9b01497) | 10 | 3 | 10 |
| 6 | 2019 | Lignin Valorization by Cobalt‐Catalyzed Fractionation of Lignocellulose to Yield Monophenolic Compounds | [10.1002/cssc.201802497](https://doi.org/10.1002/cssc.201802497) | 6 | 2 | 11 |
| 7 | 2019 | c9gc02139f 5841..5851 ++ | [10.1039/c9gc02139f](https://doi.org/10.1039/c9gc02139f) | 11 | 0 | 0 |
| 8 | 2019 | c8gc03511c 1498..1504 ++ | [10.1039/c8gc03511c](https://doi.org/10.1039/c8gc03511c) | 7 | 0 | 0 |
| 9 | 2019 | Differences in S/G ratio in natural poplar variants do not predict catalytic depolymerization monomer yields | [10.1038/s41467-019-09986-1](https://doi.org/10.1038/s41467-019-09986-1) | 10 | 1 | 5 |
| 10 | 2020 | Highly Efficient Reductive Catalytic Fractionation of Lignocellulosic Biomass over Extremely Low-Loaded Pd Catalysts | [10.1021/acscatal.0c03393](https://doi.org/10.1021/acscatal.0c03393) | 20 | 4 | 12 |
| 11 | 2020 | Efficient Conversion of Pine Wood Lignin to Phenol | [10.1002/cssc.202000485](https://doi.org/10.1002/cssc.202000485) | 6 | 0 | 0 |
| 12 | 2020 | Zeolite‐Assisted Lignin‐First Fractionation of Lignocellulose: Overcoming Lignin Recondensation through Shape‐Selective Catalysis | [10.1002/cssc.202000330](https://doi.org/10.1002/cssc.202000330) | 10 | 3 | 16 |
| 13 | 2020 | d0gc02781b 7435..7447 ++ | [10.1039/d0gc02781b](https://doi.org/10.1039/d0gc02781b) | 13 | 4 | 30 |
| 14 | 2021 | Molybdenum-catalyzed hydrogenolysis of herbaceous biomass: A procedure integrated lignin fragmentation and components fractionation | [10.1016/j.biortech.2021.124977](https://doi.org/10.1016/j.biortech.2021.124977) | 7 | 1 | 0 |
| 15 | 2021 | β‐Zeolite‐Assisted Lignin‐First Fractionation in a Flow‐Through Reactor | [10.1002/cssc.202101157](https://doi.org/10.1002/cssc.202101157) | 13 | 1 | 5 |
| 16 | 2021 | Lignin First: Confirming the Role of the Metal Catalyst in Reductive Fractionation | [10.1021/jacsau.1c00018](https://doi.org/10.1021/jacsau.1c00018) | 5 | 0 | 0 |
| 17 | 2021 | Effects of metal sites and acid sites on the hydrogenolysis of cornstalks in supercritical ethanol during lignin-first fractionation | [10.1039/D1SE01403J](https://doi.org/10.1039/D1SE01403J) | 10 | 4 | 21 |
| 18 | 2022 | Reductive Catalytic Fractionation of Lignocellulosic Biomass: Unveiling of the Reaction Mechanism | [10.1021/acssuschemeng.2c03788](https://doi.org/10.1021/acssuschemeng.2c03788) | 11 | 4 | 28 |
| 19 | 2022 | Lignin‐First Depolymerization of Lignocellulose into Monophenols over Carbon Nanotube‐Supported Ruthenium: Impact of Lignin Sources | [10.1002/cssc.202200365](https://doi.org/10.1002/cssc.202200365) | 11 | 0 | 0 |
| 20 | 2022 | Integrating bio-oil and carbohydrate valorization on the fractionation of sugarcane bagasse via Organosolv process using Mo2C-based catalysts | [10.1016/j.fuproc.2022.107208](https://doi.org/10.1016/j.fuproc.2022.107208) | 17 | 3 | 23 |
| 21 | 2022 | A hemicellulose and lignin-first process for corn stover valorization catalyzed by aluminum sulfate in γ-butyrolactone/water co-solvent | [10.1039/d2gc01692c](https://doi.org/10.1039/d2gc01692c) | 14 | 0 | 0 |
| 22 | 2022 | Metal/acid bifunctional catalysts for the reductive catalytic fractionation of lignocellulose into phenols and holocellulose | [10.1016/j.jece.2022.108085](https://doi.org/10.1016/j.jece.2022.108085) | 12 | 2 | 15 |
| 23 | 2022 | Rational highly dispersed ruthenium for reductive catalytic fractionation of lignocellulose | [10.1038/s41467-022-32451-5](https://doi.org/10.1038/s41467-022-32451-5) | 11 | 0 | 0 |
| 24 | 2022 | Catalyst choice impacts aromatic monomer yields and selectivity in hydrogen-free reductive catalytic fractionation | [10.1039/d2re00275b](https://doi.org/10.1039/d2re00275b) | 7 | 0 | 0 |
| 25 | 2023 | Upgradation of sugarcane bagasse lignin: Fractionation to cyclic alcohols production | [10.1016/j.cattod.2022.05.037](https://doi.org/10.1016/j.cattod.2022.05.037) | 12 | 3 | 19 |
| 26 | 2023 | Toward a Hydrogen‐Free Reductive Catalytic Fractionation of Wheat Straw Biomass | [10.1002/cssc.202300103](https://doi.org/10.1002/cssc.202300103) | 14 | 3 | 27 |
| 27 | 2022 | Reductive Catalytic Fractionation of Wheat Straw Biomass | [10.1021/acssuschemeng.2c02012](https://doi.org/10.1021/acssuschemeng.2c02012) | 13 | 3 | 18 |

---

## Implemented POC Functionality vs. Proposed Future Enhancements

- **Implemented:** 27-paper Docling ingestion, section/table/footnote linking, compact Table-First contextualization, dual local Qdrant indexes (`rcf_conventional` & `rcf_contextual`), two-pass 6-category extraction (`278` grounded runs, deterministic unit normalization), NVIDIA NIM default routing with SQLite caching, `v2_structured_hybrid` QA with auto paper scoping & guaranteed Table/Methods slots, Module 7 benchmark, and 4-tab Streamlit interface.
- **Proposed Future Enhancements:** Re-run Module 7 on the upgraded `v2_structured_hybrid` pipeline, canonicalize `yield_basis` phrasing and optional-additive extraction across all 27 papers (e.g., Brienza Table 1–2 `"or absent"` phrasing), extract prose-only experimental runs for papers with 0 tables, align legacy pre-upgrade test modules (`tests/test_extraction.py`, `test_module3.py`, `test_ingestion.py`), add GPU-accelerated embedding/reranking support, and deploy with a server-mode Qdrant instance for multi-user hosting.
