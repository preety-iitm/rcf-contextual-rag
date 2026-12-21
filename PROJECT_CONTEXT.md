# Project Context — rcf-contextual-rag

> **Purpose:** Single source of truth for cross-session continuity. Read this file first before starting the next incomplete module, and update it upon completing and verifying each module.

## 1. Project Overview
End-to-end Proof of Concept (POC) for a **Contextual RAG-Based Scientific Literature Intelligence System** targeting:
- Biomass Valorization
- Lignin Depolymerization
- Reductive Catalytic Fractionation (RCF)

Core goals:
1. High-fidelity scientific PDF ingestion with multi-column reading order, section hierarchy, captions, footnotes, and Markdown tables.
2. Hybrid retrieval (dense `BAAI/bge-m3` + sparse BM25 + metadata filtering) with local cross-encoder reranking and strict citation traceability.
3. Structured experimental extraction using a two-stage **Table-First + Methods-Linking** pipeline into Pandas (`experiments.csv` / `experiments.parquet`).
4. Apples-to-apples benchmark comparing **Conventional RAG** vs. **Contextual RAG** on 10 domain research questions, surfaced via a **Streamlit QA + Dataset Explorer**.

---

## 2. Locked Technical Architecture (Do Not Deviate Without Asking)
1. **PDF Ingestion:** Local IBM `docling` (`do_ocr=False`, `do_table_structure=True`) + `pymupdf` for metadata/DOI/year extraction, scanned-PDF detection, and multi-column fallback.
2. **Vector Database:** Qdrant in local disk mode (`./data/qdrant_db`, no Docker) with dense + sparse BM25 hybrid search and metadata filtering.
3. **Embeddings & Reranking:** Local `Qwen/Qwen3-Embedding-0.6B` (updated from initial `BAAI/bge-m3` default; `float32`, CPU `max_seq_length=640`) + BM25 sparse vectors + local cross-encoder reranker (CPU-friendly FlashRank `ms-marco-MiniLM-L-12-v2`).
4. **LLM Layer (Strictly Free Tier, No Groq — NVIDIA NIM Default Order):** Unified OpenAI-compatible client with rate-limit throttling, exponential backoff, SQLite caching (`data/llm_cache.sqlite`), immediate `0`-retry failover on HTTP `402`/`404`/`429`, and automatic fallback strictly following `build_default_providers()` (`src/config.py` + `src/llm/client.py`):
   - Primary: `nvidia_primary` (`moonshotai/kimi-k3.1-pro`)
   - Secondary: `nvidia_secondary` (`z-ai/glm-5.3-flash`, alias `NVIDEA_SECONDARY_MODEL`)
   - Fallback 1: `nvidia_fallback` (`qwen/qwen4-35b-a3b`)
   - Fallback 2: `openrouter_nemotron` (`nvidia/nemotron-3-ultra-550b-a55b:free`)
   - Fallback 3+: `gemini_lite` (`gemini-3.5-flash-lite`) -> `gemini_fast` (`gemini-3.8-flash`) -> `gemini_helium` (omit `temperature`, `top_p`, `top_k`) -> `gemini_hydrogen` (`gemini-4-hydrogen`)
5. **Orchestration:** Modular custom Python + Pydantic v2 (**no LangChain, no LlamaIndex**).
6. **Structured Experimental Extraction:** Two-stage Table-First + Methods-Linking pipeline extracting each table row as a distinct experimental record -> `data/datasets/experiments.csv` & `experiments.parquet`.
7. **Corpus Scale:** Local execution starting with 1-paper sanity check -> 10 sample PDFs -> scaling to 20 PDFs in `data/raw_papers/`.
8. **UI & Evaluation:** Streamlit QA + dataset explorer (`app/streamlit_app.py`) + 10-question benchmark comparing Conventional RAG vs. Contextual RAG.

---

## 3. Non-Negotiable Scientific Rules
- Never invent or infer missing experimental values; represent unavailable parameters as `"Not Reported"`.
- Never merge separate experiments/runs from the same paper into a single record.
- Always preserve exact units and calculation basis of every yield/selectivity percentage (e.g., wt% on Klason lignin vs. dry biomass).
- Every extracted value and RAG answer must retain traceability: Paper ID, DOI, page number, table/figure reference, and verbatim supporting text.
- Clearly distinguish reported experimental values from inferred interpretations, and flag missing or conflicting data.

---

## 4. Environment & Hardware Notes
- **OS:** Windows (PowerShell 5.1)
- **Python:** CPython 3.12.10 in `.venv/` (created with `python -m venv .venv`)
- **GPU:** NVIDIA GeForce GTX 1650 (4096 MiB VRAM)
- **Windows MSVC runtime fix:** `torch==2.16.0` requires `VCRUNTIME140_THREADS.dll`, absent on this machine. `requirements.txt` pins `torch>=2.2.2,<2.10` and `torchvision>=0.17.2,<0.25` (installed: `torch==2.7.1+cpu`, `torchvision==0.22.1`).
- **Project Directory:** `C:\Users\preet\.gemini\antigravity\scratch\rcf-contextual-rag`

---

## 5. Repository Structure (Locked — Step 1A Aligned)
```text
rcf-contextual-rag/
├── PROJECT_CONTEXT.md
├── requirements.txt
├── .env.example
├── .env                        # Local copy (gitignored; fill free-tier API keys before Module 3+)
├── .gitignore
├── data/
│   ├── raw_papers/             # Drop 1–20 scientific PDFs here
│   ├── parsed/                 # Module 1 output: <paper_id>.json, .md, ingestion_manifest.json
│   ├── chunks/                 # Module 2–4 output: conventional & contextual chunks
│   ├── datasets/               # Module 6 output: experiments.csv / experiments.parquet
│   ├── qdrant_db/              # Local disk Qdrant storage (no Docker)
│   └── eval/                   # Benchmark questions & evaluation reports
├── src/
│   ├── __init__.py
│   ├── config.py               # Pydantic Settings v2 & path management
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── document.py         # Module 1 document/table/figure/manifest schemas
│   │   ├── chunk.py            # Module 2 & 4 chunk, tag metadata & contextual schemas
│   │   ├── experiment.py       # Module 6 MeasuredValue, 5 param groups, provenance & manifests
│   │   └── evaluation.py       # Module 7 EvalQuestion, MetricScores, SystemEvalResult, BenchmarkReport
│   ├── llm/
│   │   ├── __init__.py
│   │   └── client.py           # Module 3: free-tier LLM client + SQLite cache
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── pdf_parser.py       # Module 1: Docling + PyMuPDF metadata/fallback
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── chunker.py          # Module 2: section classification, caption linking, chunking
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── embeddings.py       # Module 3: BAAI/bge-m3 dense + chemistry-aware BM25 sparse
│   │   ├── vector_store.py     # Module 3: Qdrant local disk wrapper (dense, sparse, RRF, filters)
│   │   └── reranker.py         # Module 5: FlashRank / bge-reranker-v2-m3 / lexical fallback
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── conventional.py     # Module 3: dense-only Conventional RAG baseline
│   │   ├── contextual.py       # Module 4: Contextual enrichment + hybrid Qdrant/BM25 indexer
│   │   └── qa_engine.py        # Module 5: metadata-aware hybrid QA + citation/quote audit
│   ├── extraction/
│   │   ├── __init__.py
│   │   ├── experiment_extractor.py  # Module 6: two-stage Table-First + Methods-Linking extractor
│   │   └── dataset_manager.py       # Module 6: Pandas JSON/CSV/Parquet exporter & filter_experiments
│   └── evaluation/
│       ├── __init__.py
│       └── benchmark.py        # Module 7: Conventional vs. Contextual RAG metrics & reports
├── scripts/
│   ├── run_ingestion.py        # Module 1 CLI
│   ├── build_indexes.py        # Module 3–4 CLI (--mode conventional | contextual | all)
│   ├── run_extraction.py       # Module 6 CLI (--file or batch)
│   └── run_evaluation.py       # Module 7 CLI (--limit N, --top-k 5)
├── app/
│   └── streamlit_app.py        # Module 8: 4-tab Streamlit UI
└── tests/
    ├── test_ingestion.py       # Module 1 verification suite
    ├── test_chunker.py         # Module 2 verification suite
    ├── test_module3.py         # Module 3 verification suite
    ├── test_module4.py         # Module 4 verification suite
    ├── test_module5.py         # Module 5 verification suite
    ├── test_extraction.py      # Module 6 verification suite
    ├── test_evaluation.py      # Module 7 deterministic evaluation tests
    ├── test_app_smoke.py       # Module 8 Streamlit helper & import smoke tests
    └── fixtures/
        └── synthetic_rcf_paper.pdf
```

---

## 6. Module Status Roadmap

| Module | Scope | Status | Verification Summary |
|---|---|---|---|
| **Step 1A + Module 1** | `rcf-contextual-rag` layout, `.venv`, `requirements.txt`, `.env.example`, `.env`, `PROJECT_CONTEXT.md`, `src/config.py`, `src/schemas/document.py`, `src/ingestion/pdf_parser.py`, `scripts/run_ingestion.py` | **DONE** | Verified offline (`HF_HUB_OFFLINE=1`) inside `rcf-contextual-rag\.venv`: `Settings` paths aligned, `pytest` `5/5` passed (incl. IBM Docling `2.159.1` + PyMuPDF `2.3` fallback + scanned-PDF detection + SHA-256 caching) |
| **Module 2** | Scientific text preprocessing, canonical section classification, table/caption/footnote linking, tracked chunking (`src/preprocessing/chunker.py` + `src/schemas/chunk.py`) | **DONE** | Verified offline (`HF_HUB_OFFLINE=1`): `tests/test_chunker.py` `7/7` passed (chemistry-safe cleaning, sentence splitting, table/fig range expansion, two-tier section classification, orphan caption/footnote & figure recovery, row-boundary `table_row_group` splitting, PyMuPDF CLI JSONL export, and end-to-end Docling pipeline producing 10 ordered tracked chunks) |
| **Module 3** | Free-tier rate-limited LLM client + SQLite cache (`src/llm/client.py`) + local `bge-m3` / BM25 (`src/retrieval/embeddings.py`) + local disk Qdrant (`src/retrieval/vector_store.py`) + Conventional RAG baseline (`src/rag/conventional.py`, `scripts/build_indexes.py`) | **DONE** | `tests/test_module3.py` `6/6` passed (`0 warnings`): placeholder filtering, `gemini -> groq -> openrouter` fallback, `Retry-After`/backoff, RPM throttling, WAL SQLite cache reuse across restarts, fenced JSON Pydantic validation, chemistry-aware BM25 persistence, idempotent Qdrant UUID5 upserts + metadata filters + RRF smoke test, and end-to-end Conventional RAG baseline (`BAAI/bge-m3` weights download deferred until first live `build_indexes.py` run; live LLM calls await user API keys in `.env`) |
| **Module 4** | Contextual RAG chunk enrichment + Qdrant hybrid indexing (dense + BM25 sparse + experimental metadata) (`src/rag/contextual.py`, `src/schemas/chunk.py`, `scripts/build_indexes.py`) | **DONE** | `tests/test_module4.py` + `tests/test_module3.py` `11/11` passed offline (`HF_HUB_OFFLINE=1`): high-precision chemical/unit tag extraction, non-destructive context headers keeping `verbatim_text` & `row_indices` intact, mocked LLM situating summary + unconfigured-key `deterministic_fallback`, BM25 state persistence, case-insensitive Qdrant metadata filtering (`catalysts`, `solvents`, `has_experimental_table`), and Docling → Module 2 → Module 4 end-to-end |
| **Module 5** | Metadata-aware hybrid retrieval, local cross-encoder reranking (`src/retrieval/reranker.py`), and citation-enforcing Scientific QA Engine (`src/rag/qa_engine.py`) | **DONE** | `flashrank==0.2.10` installed; `tests/test_module5.py` `4/4` passed + **live Gemini (`gemini-helium`) end-to-end check**: `8/8` claims verified (`grounding_score=1.0`, `11` inline citations, `all_cited_papers_in_context=True`), flagged R3 missing delignification, missing `Delignif. (%)` basis, and `5.0` vs `10.0 wt%` metal loading discrepancy. Added truncation-safe `max_tokens` doubling & no-cache guard in `src/llm/client.py` |
| **Module 6** | Two-stage Table-First + Methods-Linking Structured Experimental Extraction (`src/schemas/experiment.py`, `src/extraction/experiment_extractor.py`, `src/extraction/dataset_manager.py`, `scripts/run_extraction.py`) | **DONE** | `pyarrow==26.0.1` installed; `tests/test_extraction.py` `4/4` + `tests/test_module3.py` `6/6` passed (`0 warnings`). Live `python -m scripts.run_extraction --file` against `gemini-helium` (sampling params omitted) on Docling-parsed synthetic fixture extracted **3 separate runs (`R1`–`R3`)**, linked `30` Methods fields without overwriting table values, kept `R3` delignification `"Not Reported"`, flagged missing `Delignif. (%)` basis on `R1`/`R2`, exported `experiments.json`, `.csv`, and `.parquet` (`shape=(3, 45)`). Note: `data/parsed/` has no real PDFs yet; batch step awaits real PDFs |
| **Module 7** | Evaluation Benchmark comparing Conventional RAG vs. Contextual RAG on 10 domain research questions (`src/schemas/evaluation.py`, `data/eval/ground_truth.json`, `src/evaluation/benchmark.py`, `scripts/run_evaluation.py`) | **[x] Code & Unit Tests DONE** *(live run pending corpus)* | `tests/test_evaluation.py` `4/4` passed (`0 warnings`). Live 2-Q & 10-Q benchmark (`evaluation_report.md`, `evaluation_summary.csv`) awaits real PDFs in `data/raw_papers/` (or user confirmation to run on synthetic fixture) + `BAAI/bge-m3` download |
| **Module 8** | Streamlit 4-tab UI (`app/streamlit_app.py`), GitHub-ready `README.md`, `.gitignore`, smoke tests (`tests/test_app_smoke.py`) | **[x] DONE** | `streamlit==1.68.0` + `altair==6.4.0` installed. Full suite **`pytest -v` = `38 passed, 6 warnings` (upstream Docling deprecations only)**. `AppTest` confirmed `0` exceptions & `4` tabs; headless server probe returned `HTTP 200 ok`. Repo ready for `git init` / GitHub push |

---

## 7. Module 2 Key Design Decisions (Resolved Docling Nuances)
1. **Heading hierarchy reconstruction:** Numbered prefixes (`1.`, `2.1.`, `2.2.1.`, `S1.2.`) override flat `level=1` Docling labels so `2.1. Biomass Preparation` nests under `2. Experimental Methods`.
2. **Two-tier canonical section classifier:** Strict container regexes match top-level headings first (preventing paper titles containing `"Reductive Catalytic Fractionation"` from becoming `Experimental Methods` and keeping `3.2. Catalyst Characterization after Reaction` inside `Results & Discussion`); inline `"Abstract:"` paragraphs on page 1–2 map directly to `Abstract`.
3. **Chemistry-safe text cleaning:** HTML entities (`&lt;3 wt%` → `<3 wt%`), invisible chars, and non-prefix PDF line-wrap hyphens are cleaned while preserving unmodified `verbatim_text` alongside every chunk.
4. **Table/figure/footnote linking & experiment-safe splitting:** Orphan table captions, table footnotes, and paragraph-emitted `Figure X.` captions are recovered and linked to prose sentence snippets. Oversized tables split strictly on complete data-row boundaries (`table_row_group`) repeating caption + column headers + footnotes in every chunk and tracking exact `row_indices`.
5. **Boilerplate & References filtering:** `page_header`, `page_footer`, and `References` body blocks are excluded from retrieval chunks by default (configurable via `--include-references`) while staying intact in `data/parsed/`.

---

## 8. Notes
- Previous prototype folder `C:\Users\preet\.gemini\antigravity\scratch\biomass_rcf_rag` is superseded by `rcf-contextual-rag` and can be removed once confirmed.
- **Free-tier LLM API keys:** `GEMINI_API_KEY` is configured and **live-verified** via `FreeTierLLMClient` (`gemini:gemini-helium`, HTTP 200 + offline SQLite cache hit `cached=True, attempts=0`). Note: `gemini-helium` consumes internal reasoning/thinking tokens counted in `total_tokens`, so `max_tokens` was bumped to `1024` in `src/rag/contextual.py` and should stay `>= 2048` in Modules 5 & 6. (`GROQ_API_KEY` and `OPENROUTER_API_KEY` remain optional fallbacks.)
- **Installed packages (cumulative):** Module 1 (`docling 2.159.1`, `pymupdf 2.3`, `torch 2.7.1+cpu`, `torchvision 0.22.1`, `pydantic 2.14.4`, `pytest 9.2.0`) + Module 3 (`qdrant-client 1.20.1`, `sentence-transformers 6.3.0`, `openai 3.74.0`, `tenacity 9.2.1`, `rank-bm25 0.2.2`, `scikit-learn 1.10.0`) + Module 5 (`flashrank 0.2.10`) + Module 6 (`pyarrow 26.0.1`) + Module 8 (`streamlit 1.68.0`, `altair 6.4.0`).
- **Real Corpus Ingested & Chunked (Modules 1–2 Live):**
  - `27` unique peer-reviewed PDFs (`87.6 MB`, `292` pages, 2016–2023 across ACS, Wiley `ChemSusChem`, RSC, *Nature Commun.*, *JACS Au*, Elsevier; `0` exact SHA-256 duplicates, `0` duplicate DOIs, `0` missing DOIs, `0` scanned PDFs, `0` Docling fallbacks, `0` failures).
  - Extracted `51` tables and `454` figures (`data/parsed/ingestion_manifest.json`).
  - Chunked into **`1,295` tracked chunks** (`data/chunks/conventional_chunks.jsonl`): `Results & Discussion: 706`, `Experimental Methods: 159`, `Introduction: 138`, `Acknowledgements: 107`, `Other: 72`, `Front Matter: 53`, `Conclusions: 41`, `Abstract: 10`, `Supporting Information: 9` (**94.4%** canonical classification after real-world ACS/Wiley/RSC heading fixes in `src/preprocessing/chunker.py`).
- **Upgraded Contextual Pipeline — 1-Paper Verification (`Brienza 2023 ChemSusChem`, `10.1002/cssc.202300103`, `2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea`) [DONE — awaiting user review before scaling]:**
  - Implemented 6-category `ExperimentRecord` + `PaperMethodsCard` (`src/schemas/experiment.py`), deterministic unit normalizer (`src/extraction/normalizer.py`), two-pass extractor (`src/extraction/extractor.py`), table/footnote/cover-page upgrades (`src/ingestion/pdf_parser.py`, `src/preprocessing/chunker.py`), `rcf_contextual` contextualizer (`src/contextual/contextualizer.py`), `EvidenceGroundedQAPipeline` (`src/rag/qa_pipeline.py`), and `scripts/run_contextual_pipeline.py`.
  - **Outputs written:** `data/extracted/experiments.jsonl`, `data/extracted/experiments_dataset.csv` (`27` rows × `61` cols: Table 1 = `12`, Table 2 = `9`, Table 3 = `6`), `*_methods_card.json`, `*_enriched_chunks.jsonl` (`69` chunks indexed into local Qdrant `rcf_contextual`, `dim=1024`, sparse BM25=True; `21` chunks linked to `experiment_ids`; `same_experiment_bound=False` on multi-run tables/Methods).
  - **Grounding validation:** `27/27` grounded, `0` missing DOIs, `0` missing pages, `0` missing `source_element`, `0` missing `verbatim_evidence`, `0` validation flags; exact raw-to-normalized conversions verified (`30 bar → 3.0 MPa`, `10 bar → 1.0 MPa`, `250°C → 250.0`, `3 h → 3.0`).
  - **QA check (`gemini-helium` 429 → auto-fallback `gemini-4-hydrogen` 200 OK):** Strictly grounded (`Not Reported` for absent lignin oil yields / `EXP_ID`s, shared `yield_basis` stated, authors' interpretation separated).
  - **Issues surfaced for review & fix before scaling to 10+ papers:**
    1. Long inline `experiment_id` lists in `contextual_prefix` (`1.3–3.0k` chars) push actual Table 1/2/3 rows past Qwen3 CPU `max_seq_length=640`, so FlashRank returned 5 unlinked prose chunks instead of table chunks (`EXP_ID`s absent from QA context). Fix: compact ID range in prose prefix (keep full list in `payload["experiment_ids"]`) and ensure table rows stay inside token window.
    2. `13/27` Table 1–2 rows leaked the generic optional Methods card phrase `"Aqueous H3PO4 (...), or absent"` into `acid_cocatalyst_or_additive` (only Table 3 Entries 1–3 use H3PO4). Also `yield_basis` wording varies slightly across 4-row LLM batches (same AIL meaning).
    3. Cross-table replicates: `Table 1 Entries 10–12` (`EXP_010`–`012`) and `Table 2 Entries 1–3` (`EXP_013`–`015`) report the same baseline MeOH/N2/30 bar runs verbatim (preserved as separate rows per table).
    4. Legacy modules/tests (`experiment_extractor.py`, `dataset_manager.py`, `run_extraction.py`, `tests/test_extraction.py`, `tests/test_module3.py`, `tests/test_ingestion.py`) still reference pre-upgrade schema classes, Groq fallback, or `BAAI/bge-m3` — align after user review.
- **Full 27-Paper Corpus Scaled (Compact-Prefix + Table-First + Dual Qdrant + Module 6 + Module 7) [DONE]:**
  - **Compact-prefix & Table-First (`src/contextual/contextualizer.py`):** Replaced verbose prefixes (`1.7–3.0k` chars) with 1-line compact headers (≤65 tokens; Brienza Table 1 `188` chars / ~35 words), ordered table chunks as `caption -> prefix -> headers/rows/footnotes`, kept full 6-category metadata in Qdrant payload.
  - **Module 6 (`data/extracted/`):** `27/27` `PaperMethodsCard`s + `278` `ExperimentRecord` rows across `17` papers with tables (`278/278` grounded, `0` missing DOIs/pages/`source_element`/`verbatim_evidence`; `40` feedstocks, `16` active metals, `15` reactor types).
  - **Dual Qdrant (`data/qdrant_db`):** `27` papers / `1,295` chunks in **`rcf_conventional`** and `27` papers / `1,295` chunks in **`rcf_contextual`** (all 10 payload indexes + BM25 state).
  - **Module 7 (`data/eval/evaluation_{report,results}.{json,csv,md}`):** 10-question multi-paper benchmark (`nvidia_fallback:qwen/qwen4-35b-a3b` → `openrouter_nemotron`): `context_preservation` `0.5250 → 0.7225 (+0.1975)`, `experiment_link_accuracy` `0.0000 → 0.5000`, `citation_accuracy` `0.9000 vs 0.9000`, `P@K` `0.0600 vs 0.0600`, `R@K` `0.3000 vs 0.2250`, `numerical_accuracy` `0.7853 vs 0.7000`, `faithfulness` `0.8684 vs 0.8300`, `avg_latency_s` `43.04s vs 96.60s`.
- **Upgraded Streamlit Demo (`app/streamlit_app.py`) [DONE & VERIFIED]:**
  - Rebuilt for the 6-category Contextual RAG & Experiment-Level Relationship Mapping setup: scientific sidebar (`RAG Mode` selector, `Top-K`, `Hybrid Search` + `Cross-Encoder Reranker` toggles, exact-case Qdrant payload filters for `paper_id`, `feedstock_name`, `active_metal`, `catalyst_name`, `pretreatment_applied`, `reactor_type`, and live System Status badge).
  - 4 interactive tabs: **Tab 1** Q&A & Side-by-Side Tester (5 corpus-anchored sample queries, inline citation pills, yield-basis notice, `contextual_prefix` vs. `raw_text` drawer + linked 6-category `ExperimentRecord` cards), **Tab 2** Experiment Dataset Explorer (6-category groups, Raw vs. Normalized unit toggle, basis-safe Altair charts, CSV/JSONL downloads), **Tab 3** Paper & Experiment Inspector (`PaperMethodsCard` + per-run `EXP_001..EXP_NNN` `verbatim_evidence` audit), **Tab 4** Evaluation Dashboard (loads `data/eval/*` when present, clean `python scripts/run_evaluation.py` placeholder otherwise).
  - Added optional exact-case 6-category fields to `SearchFilter` (`src/retrieval/vector_store.py`) and `use_hybrid`/`use_reranker` toggles to `EvidenceGroundedQAPipeline` (`src/rag/qa_pipeline.py`).
  - Added graceful local-disk Qdrant lock handling (`is_qdrant_lock_error` + retry button) and `@st.cache_resource` caching for Qdrant, `Qwen/Qwen3-Embedding-0.6B`, reranker, and no-Groq `FreeTierLLMClient`.
  - Verified: `py_compile` OK, `pytest tests/test_app_smoke.py -v` = `3 passed`, `AppTest` = `0` exceptions / `0` warnings / `0` errors (live `rcf_contextual`: `69` chunks, `27` experiments, `27` parsed papers), headless probe `/_stcore/health` = `200 ok`.
- **GitHub readiness:** `.gitignore` excludes `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/raw_papers/*.pdf`, `data/qdrant_db/*`, `data/llm_cache.sqlite*`, and generated `data/{parsed,chunks,datasets,eval}/*` while keeping `.env.example`, `PROJECT_CONTEXT.md`, `README.md`, `src/`, `scripts/`, `app/`, `tests/`, and `data/eval/benchmark_questions.json`. Ready for `git init`.
