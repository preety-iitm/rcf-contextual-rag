# rcf-contextual-rag

**Contextual RAG-Based Scientific Literature Intelligence System** for **Biomass Valorization**, **Lignin Depolymerization**, and **Reductive Catalytic Fractionation (RCF)**.

Built with **custom Python + Pydantic v2** (no LangChain, no LlamaIndex) to enforce scientific rigor: exact unit and calculation-basis preservation (`wt% initial AIL` vs. `wt% Klason lignin` vs. `wt% dry biomass`), strict `"Not Reported"` discipline for missing parameters, non-merged per-run experimental records, and full verbatim provenance (`paper_id`, `DOI`, `page_number`, `table/figure ref`, `EXP_ID`, `verbatim_evidence`).

---

## Key Highlights (27-Paper Live Corpus)

- **Corpus Ingested (Local IBM Docling + PyMuPDF):** **27 peer-reviewed papers** (2016–2023 across ACS, Wiley *ChemSusChem*, RSC, Elsevier, *Nature Commun.*, *JACS Au*), **292 pages**, **51 tables**, **454 figures**, **1,295 tracked chunks** (`0` missing DOIs, `0` Docling fallbacks).
- **Dual Local Disk Qdrant Indexes (`data/qdrant_db`, no Docker):**
  - `rcf_conventional`: **1,295 raw dense-only chunks** (baseline)
  - `rcf_contextual`: **1,295 compact-prefix (`≤65` tokens) + Table-First enriched chunks** with dense + chemistry-aware BM25 sparse vectors and 10 metadata payload fields (`paper_id`, `doi`, `section`, `feedstock_name`, `pretreatment_applied`, `active_metal`, `catalyst_name`, `reactor_type`, `yield_basis`, `experiment_ids`).
- **Two-Pass Structured Experimental Extraction (Module 6):** **27/27 `PaperMethodsCard`s** + **278 grounded `ExperimentRecord` rows** across 17 table-bearing papers (`40` feedstocks, `16` active metals, `15` reactor types; `278/278` grounded, `0` missing DOIs/pages/`source_element`/`verbatim_evidence`).
- **Structured Hybrid QA (`v2_structured_hybrid`):** Auto paper-entity detection & hard `paper_id` filtering, guaranteed Table (`≥2`) + Experimental Methods (`≥1`) chunk slots, `[STRUCTURED METHODS CARD]` (including stirring speed extraction) + `[STRUCTURED EXPERIMENT RECORDS]` injection (Contextual RAG only), and explicit `N2`/`Ar`/`He`/`autogenous` = `H2-free` handling.

---

## Architecture

```mermaid
flowchart LR
    PDF["27 Scientific PDFs (data/raw_papers/)"] --> M1["Module 1: Docling (OCR off, TableFormer on) + PyMuPDF Metadata"]
    M1 --> M2["Module 2: Section Hierarchy, Table/Caption/Footnote Linking & Tracked Chunking"]
    M2 --> M3["Module 3: Conventional RAG Baseline (Dense-only Qdrant: rcf_conventional)"]
    M2 --> M4["Module 4: Compact Prefix (<=65 tok) + Table-First + Hybrid Qdrant (rcf_contextual)"]
    M4 --> M5["Module 5: Auto Paper Scope + Guaranteed Table/Methods + Structured Injection (v2_structured_hybrid)"]
    M1 --> M6["Module 6: Two-Pass PaperMethodsCard + ExperimentRecord -> experiments.jsonl / .csv"]
    M3 --> M7["Module 7: Apples-to-Apples Evaluation Benchmark"]
    M5 --> M7
    M5 --> M8["Module 8: 4-Tab Streamlit Demo (Q&A, Dataset Explorer, Inspector, Eval Dashboard)"]
    M6 --> M8
    M7 --> M8
```

---

## Technology Stack

- **PDF Ingestion:** Local IBM `docling` (`do_ocr=False`, `do_table_structure=True`) + `pymupdf` metadata/DOI/year extraction and fallback.
- **Vector Store:** Local disk **Qdrant** (`./data/qdrant_db`, no Docker) with dense + sparse BM25 RRF hybrid search.
- **Embeddings & Reranking:** Local **`Qwen/Qwen3-Embedding-0.6B`** (`dim=1024`, `prompt_name="query"` on queries only, `float32` CPU mode) + persisted chemistry-aware **BM25** + CPU-friendly **FlashRank** (`ms-marco-MiniLM-L-12-v2`, capped at `top_n=12` candidates on CPU).
- **LLM Layer (100% Free Tier, No Groq, SQLite Cached `data/llm_cache.sqlite`):**
  - OpenAI-compatible router with per-model timeouts, immediate `0`-retry failover on HTTP `402`/`404`/`429`, `<think>...</think>` stripping, and automatic omission of `temperature`/`top_p`/`top_k` on `gemini-helium`.
  - Default chain (**NVIDIA NIM first**):
    1. `nvidia_primary` (`moonshotai/kimi-k3.1-pro`)
    2. `nvidia_secondary` (`z-ai/glm-5.3-flash`)
    3. `nvidia_fallback` (`qwen/qwen4-35b-a3b`)
    4. `openrouter_nemotron` (`nvidia/nemotron-3-ultra-550b-a55b:free`)
    5. `gemini_lite` (`gemini-3.5-flash-lite`) → `gemini_fast` (`gemini-3.8-flash`) → `gemini_helium` → `gemini_hydrogen` (`gemini-4-hydrogen`)
- **UI & Data:** Custom Python + Pydantic v2 + Pandas + PyArrow + Altair + Streamlit.

---

## Evaluation Benchmark Summary (27-Paper Corpus, 10 Questions, `Top-K = 5`)

Results from [`data/eval/evaluation_report.md`](data/eval/evaluation_report.md) comparing `rcf_conventional` (`1,295` chunks) vs. `rcf_contextual` (`1,295` compact-prefix + Table-First chunks with upgraded `v2_structured_hybrid` retrieval):

| Metric | Conventional RAG | Contextual RAG | Delta |
| --- | ---: | ---: | ---: |
| `context_preservation` | `0.5250` | **`0.8250`** | **`+0.3000`** |
| `experiment_link_accuracy` | `0.0000` | **`0.9000`** | **`+0.9000`** |
| `citation_accuracy` | **`1.0000`** | `0.9375` | `-0.0625` |
| `retrieval_precision_at_k` | `0.0600` | **`0.1200`** | **`+0.0600`** |
| `retrieval_recall_at_k` | `0.3000` | **`0.4250`** | **`+0.1250`** |
| `retrieval_relevance` | `0.1800` | **`0.2725`** | **`+0.0925`** |
| `numerical_extraction_accuracy` | `0.7794` | **`0.9706`** | **`+0.1912`** |
| `faithfulness` | `0.9007` | **`0.9649`** | **`+0.0641`** |
| `complete_experimental_context` | `0.9333` | **`1.0000`** | **`+0.0667`** |
| `avg_latency_s` | `53.83` | `94.91` | `+41.08` |

> *Run metadata:* Generated `2026-12-21T07:40:20Z` using `Qwen/Qwen3-Embedding-0.6B`, `flashrank:ms-marco-MiniLM-L-12-v2`, and `nvidia_fallback:qwen/qwen4-35b-a3b` → `gemini_lite:gemini-3.5-flash-lite` (latency reflects `qwen4-35b-a3b` thinking-token timeouts before failover; direct `gemini-3.5-flash-lite` averages ~`6.5 s` per query). On the live Brienza et al. (2023) H₂-free superlative verification test, Conventional RAG pulled 3/5 chunks from wrong papers (`0` tables, `0` Methods) and returned `120 mL methanol` (`EXP_ID: Not Reported`), whereas Contextual RAG (`v2_structured_hybrid`) pulled **5/5 Brienza chunks** (`2` tables + `Methods`) and returned the exact winning run (`EXP_018`, Table 2 Entry 6 p. 6: `300 mL Parr`, `750 rpm`, `120 mL EtOH`, `250 °C`, `30 bar N₂`, `6 h`, **`19.9 ± 1.5 wt%`** monomers, **`124 ± 4 wt%`** oil on `wt% initial AIL`) in **`6.48 s`**.

---

## Quickstart

```powershell
git clone https://github.com/preety-iitm/rcf-contextual-rag.git
cd rcf-contextual-rag
python -m venv .venv
.\.venv\Scriptsctivate
pip install -r requirements.txt
copy .env.example .env
# Add your free-tier API keys to .env (NVIDIA_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY)
```

> **Note on raw PDFs:** Copyrighted publisher PDFs are excluded from version control via `.gitignore` (`data/raw_papers/*.pdf`). Download any papers via the DOI links in the catalog below (or [`data/paper_catalog.csv`](data/paper_catalog.csv)) and drop them into `data/raw_papers/`.

```powershell
# 1. Ingest PDFs (Docling + PyMuPDF)
python scripts/run_ingestion.py --max-papers 27

# 2. Preprocess & chunk
python -m src.preprocessing.chunker --input data/parsed --output-dir data/chunks

# 3. Extract 6-category datasets, rebuild both Qdrant indexes & run Module 7 eval
python scripts/scale_27_papers.py --stage extract
python scripts/scale_27_papers.py --stage index --batch-size 16
python scripts/scale_27_papers.py --stage eval

# 4. Launch 4-tab Streamlit UI
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
rcf-contextual-rag/
├── PROJECT_CONTEXT.md          # Architecture & milestone log
├── README.md                   # Documentation, benchmark & 27-paper catalog
├── requirements.txt
├── .env.example                # Safe placeholder env template
├── data/
│   ├── paper_catalog.csv       # Complete 27-paper metadata + DOI catalog
│   ├── extracted/              # 27 PaperMethodsCards + 278 ExperimentRecords (.jsonl/.csv)
│   └── eval/                   # Ground-truth benchmarks + evaluation reports (.json/.csv/.md)
├── src/
│   ├── config.py               # Pydantic Settings v2
│   ├── schemas/                # document, chunk, 6-category experiment, evaluation schemas
│   ├── llm/client.py           # Free-tier NVIDIA NIM -> OpenRouter -> Gemini router + SQLite cache
│   ├── ingestion/pdf_parser.py # Docling + PyMuPDF parser
│   ├── preprocessing/chunker.py# Section classifier, caption/footnote linker, chunker
│   ├── contextual/contextualizer.py # Compact <=65-tok prefix + Table-First enrichment
│   ├── retrieval/              # Qwen3-Embedding-0.6B + BM25 + Qdrant + FlashRank
│   ├── rag/                    # Conventional baseline + v2_structured_hybrid Contextual QA
│   ├── extraction/             # Two-pass extractor + unit normalizer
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

- **Implemented:** 27-paper Docling ingestion, section/table/footnote linking, compact Table-First contextualization, dual local Qdrant indexes (`rcf_conventional` & `rcf_contextual`), two-pass 6-category extraction (`278` grounded runs), NVIDIA NIM default routing with SQLite caching, `v2_structured_hybrid` QA with auto paper scoping & guaranteed Table/Methods slots, Module 7 benchmark, and 4-tab Streamlit interface.
- **Proposed Future Enhancements:** Re-run Module 7 on the upgraded `v2_structured_hybrid` pipeline, canonicalize `yield_basis` phrasing and optional-additive extraction across all 27 papers, align legacy pre-upgrade test modules (`tests/test_extraction.py`, `test_module3.py`, `test_ingestion.py`), add GPU-accelerated embedding/reranking support, and deploy with a server-mode Qdrant instance for multi-user hosting.
