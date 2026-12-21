# Evaluation Benchmark Report: Conventional RAG vs. Contextual RAG

> **Corpus Note:** FULL 27-PAPER CORPUS BENCHMARK — Upgraded `v2_structured_hybrid` retrieval (auto paper-entity scoping, guaranteed Table>=2 + Methods>=1 slots, `PaperMethodsCard` + `ExperimentRecord` injection, H2-free atmosphere rule; compact <=65-token prefix + Table-First ordering; 1,295 chunks in both rcf_conventional and rcf_contextual).

## Run Metadata
- **Generated (UTC):** `2026-12-21T07:40:20.239134+00:00`
- **Corpus Size:** `27` paper(s)
- **Questions Evaluated:** `10`
- **Top-K:** `5`
- **Dense Embedding Model:** `Qwen/Qwen3-Embedding-0.6B`
- **Contextual Reranker Backend:** `flashrank:ms-marco-MiniLM-L-12-v2`
- **LLM Providers Used:** `gemini_lite:gemini-3.5-flash-lite, nvidia_fallback:qwen/qwen4-35b-a3b`

## Executive Comparison (All 7 Metrics)

| Metric | Conventional RAG | Contextual RAG | Abs Delta | % Delta |
|---|---:|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0600 | 0.1200 | +0.0600 | +100.00% |
| `retrieval_recall_at_k` | 0.3000 | 0.4250 | +0.1250 | +41.70% |
| `retrieval_relevance` | 0.1800 | 0.2725 | +0.0925 | +51.40% |
| `context_preservation` | 0.5250 | 0.8250 | +0.3000 | +57.10% |
| `numerical_extraction_accuracy` | 0.7794 | 0.9706 | +0.1912 | +24.50% |
| `citation_accuracy` | 1.0000 | 0.9375 | -0.0625 | -6.20% |
| `faithfulness` | 0.9007 | 0.9649 | +0.0641 | +7.10% |
| `complete_experimental_context` | 0.9333 | 1.0000 | +0.0667 | +7.10% |

## Per-Question Breakdown

### Q01 (atmosphere_comparison)
**Question:** In the wheat straw H2-free RCF study (Brienza 2023), compare lignin oil yield and phenolic monomer yield under 30 bar H2 vs. 30 bar N2 at 250 °C (3 h and 6 h), stating the exact yield basis.
**Delta Summary:** P@K +0.20 | R@K +1.00 | CtxPres +0.85

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.2000 | +0.2000 |
| `retrieval_recall_at_k` | 0.0000 | 1.0000 | +1.0000 |
| `retrieval_relevance` | 0.0000 | 0.6000 | +0.6000 |
| `context_preservation` | 0.1500 | 1.0000 | +0.8500 |
| `numerical_extraction_accuracy` | 0.0882 | 1.0000 | +0.9118 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 0.5897 | 1.0000 | +0.4103 |
| `complete_experimental_context` | 0.3333 | 1.0000 | +0.6667 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Direct Answer to the Research Question

**The specific numerical values requested — lignin oil yield and phenolic monomer yield at 30 bar H₂ vs. 30 bar N₂, 250 °C, 3 h and 6 h — are NOT REPORTED in the retrieved source chunks.** The retrieved material contains only the *figure caption* for the relevant experiment (Figure 3), not the underlying data points or the accompanying text quantifying th
- **Contextual Answer (excerpt):** ## 1. Direct matched comparison — 250 °C, 30 bar, methanol solvent, Ru/C

All four runs below share the **identical yield basis: wt% acid-insoluble lignin (AIL) contained in the initial biomass** (per the Methods Card default yield basis and the per-entry basis field), so the yields are directly comparable without normalization caveats.

| Gas | t (h) | Lignin oil yield | Phenolic monomer yield | 

### Q02 (feedstock_bagasse)
**Question:** Which catalysts, temperatures, and yields are reported for sugarcane bagasse valorization/RCF in the corpus, and what are the yield bases?
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.05

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_recall_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_relevance` | 0.0000 | 0.0000 | +0.0000 |
| `context_preservation` | 0.7000 | 0.7500 | +0.0500 |
| `numerical_extraction_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 1.0000 | 1.0000 | +0.0000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## 1. Direct sugarcane bagasse (SCB) results in the retrieved corpus

### 1.1 RCF over Ru/C — 2020 Green Chem (herbaceous feedstock comparison)

| Parameter | Reported value | Basis / note |
|---|---|---|
| Catalyst | Ru/C, 0.1 g per 1 g feedstock | Table footnote [2020_green_chem_reductive_catalytic_frac_3b350a20 | 10.1039/d0gc02781b | p.6 | Table 2, footnote a] |
| Temperature | 250 °C | Table f
- **Contextual Answer (excerpt):** Based on the provided structured experiment records and literature evidence chunks, the catalysts, temperatures, yields, and yield bases reported for sugarcane bagasse valorization and reductive catalytic fractionation (RCF) are detailed below.

---

### **Reported Experimental Values**

*Note: The following experimental values are directly extracted from the corpus records.*

* **EXP_003 (Table 1

### Q03 (non_noble_mo)
**Question:** How do non-noble MoS2 or molybdenum-based catalysts perform in lignin depolymerization/RCF in the corpus?
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_recall_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_relevance` | 0.0000 | 0.0000 | +0.0000 |
| `context_preservation` | 0.4500 | 0.7500 | +0.3000 |
| `numerical_extraction_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 1.0000 | 1.0000 | +0.0000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Scope of the retrieved corpus

The retrieved evidence base contains **only one** molybdenum-based study: an unsupported, non-noble **MoS₂** catalyst used in a "lignin-first biorefinery" (reductive catalytic fractionation-type) process on **native corn stover** in methanol [2018_rsc_advances_mos2_catalyst_lignin_f_607ed4ae | 10.1039/C7RA11947J | p.1 | Introduction]. No other Mo-, MoS₂-, NiMo-, o
- **Contextual Answer (excerpt):** ## 1. Corpus Coverage — What Is Actually Present

**Critical structural flag:** No `[STRUCTURED METHODS CARD]` or `[STRUCTURED EXPERIMENT RECORDS]` blocks were supplied with this retrieval. All five evidence chunks are **prose-only** from a **single paper**, and every chunk carries `EXP_IDs = [Not Reported]`. Consequently:

- **Only one MoS₂/molybdenum-based study exists in the retrieved corpus.**

### Q04 (acid_cocatalysis)
**Question:** How does adding aqueous H3PO4 affect lignin oil yield and phenolic monomer yield on wheat straw at 200 °C in methanol under 30 bar N2 (Table 3, Brienza 2023)?
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.2000 | 0.2000 | +0.0000 |
| `retrieval_recall_at_k` | 1.0000 | 1.0000 | +0.0000 |
| `retrieval_relevance` | 0.6000 | 0.6000 | +0.0000 |
| `context_preservation` | 0.7000 | 1.0000 | +0.3000 |
| `numerical_extraction_accuracy` | 0.0000 | 0.7059 | +0.7059 |
| `citation_accuracy` | 1.0000 | 0.3750 | -0.6250 |
| `faithfulness` | 0.5500 | 0.6489 | +0.0989 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Direct answer

In the H₂‑free RCF of wheat straw reported in Table 3 of Brienza et al., adding aqueous H₃PO₄ (800 µL of 85% H₃PO₄, final concentration 0.1 m in the reaction mixture) increases both the lignin oil yield and the phenolic monomer yield at every reaction time tested, and it strongly decreases the solid recovery [2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea | 10.1002/cssc.202300
- **Contextual Answer (excerpt):** ## 1. Scope of the comparison (all runs are H2‑free)

All six Table 3 runs are wheat straw + 0.3 g Ru/C per 3 g milled biomass, 120 mL methanol, **T = 200 °C, 30 bar N₂** (N₂ ⇒ H2‑free per rule 3), t = 0/3/6 h, ± 800 µL of 85 % aqueous H₃PO₄ [Brienza 2023, 10.1002/cssc.202300103, p. 9, Table 3, EXP_022–EXP_027; methods p. 12]. No external H₂ run is included in this comparison.

**Shared yield basi

### Q05 (h2_free_strategies)
**Question:** Compare H2-free RCF strategies across the biphasic H2-free study and hydrogen-donor solvent studies in the corpus.
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_recall_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_relevance` | 0.0000 | 0.0000 | +0.0000 |
| `context_preservation` | 0.4500 | 0.7500 | +0.3000 |
| `numerical_extraction_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 1.0000 | 1.0000 | +0.0000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** Based on the provided literature, here is a comparison of H2-free Reductive Catalytic Fractionation (RCF) strategies, specifically drawing from studies on biphasic/alternative systems and hydrogen-donor solvent approaches:

### **1. Economic and Operational Motivations for H2-free RCF**
* Employing an H2-free RCF process enables lower reactor operating pressures, which is estimated to lower the mi
- **Contextual Answer (excerpt):** Based on the provided structured experiment records and evidence chunks, here is the comparison of H2-free RCF strategies across the biphasic H2-free study and hydrogen-donor solvent studies.

---

### **1. Reported Experimental Values (H2-Free vs. External H2 / Hydrogen-Donor Solvents)**

In accordance with the instruction to treat `N2`, `Ar`, `He`, and `autogenous` atmospheres as **H2-free** and

### Q06 (solvent_mapping)
**Question:** In Brienza 2023 Table 2 (MeOH vs. EtOH vs. iPrOH at 30 bar N2, 250 °C, 6 h), map each solvent strictly to its own oil and phenolic monomer yields.
**Delta Summary:** P@K +0.20 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.2000 | 0.4000 | +0.2000 |
| `retrieval_recall_at_k` | 1.0000 | 1.0000 | +0.0000 |
| `retrieval_relevance` | 0.6000 | 0.7000 | +0.1000 |
| `context_preservation` | 0.7000 | 1.0000 | +0.3000 |
| `numerical_extraction_accuracy` | 0.7059 | 1.0000 | +0.2941 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 0.8677 | 1.0000 | +0.1323 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## 1. Critical caveat on the stated reaction conditions

The retrieved chunk of Brienza 2023 Table 2 does **not** contain the experimental-conditions footnote [a]; the column is labelled only "Experimental conditions [a] / Solvent" and "Experimental conditions [a] / Time [h]" [2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea | 10.1002/cssc.202300103 | p.6 | Table 2].

- **Temperature (250 °C): No
- **Contextual Answer (excerpt):** ## Direct Answer — Table 2, 30 bar N₂ (H₂-free), 250 °C, 6 h

All three runs below are **H₂-free** (atmosphere = N₂ at 30 bar, per the Table 2 header "T=250 °C, P=30 bar, N₂, t=0 h/3 h/6 h" [Brienza 2023, 10.1002/cssc.202300103, p. 6, Table 2, EXP_013–EXP_021]). No external H₂ is used in any of them.

**Shared yield basis for all oil and phenolic monomer values below: wt% acid-insoluble lignin (AI

### Q07 (zeolite_bifunctional)
**Question:** How do zeolite-assisted or metal-acid bifunctional catalysts affect RCF product selectivity and yields in the corpus?
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_recall_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_relevance` | 0.0000 | 0.0000 | +0.0000 |
| `context_preservation` | 0.4500 | 0.7500 | +0.3000 |
| `numerical_extraction_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 1.0000 | 1.0000 | +0.0000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Direct Answer

Within the retrieved chunks, **only one paper reports quantitative yield data for a metal–acid bifunctional RCF catalyst system** (WZr-supported metals), and **no zeolite-specific yield or selectivity numbers are present** — the zeolite source chunk is limited to Introduction/background text. Everything else retrieved concerns metal-catalyst and solvent (water) effects, not zeoli
- **Contextual Answer (excerpt):** Based on the provided evidence chunks and structured experiment records, here is how zeolite-assisted or metal-acid bifunctional catalysts affect RCF product selectivity and yields:

### **Reported Experimental Facts & Roles**

* **Zeolite-Assisted Catalysts:** 
  * Protonic zeolites (such as commercial $\beta$-zeolites) act as bifunctional catalysts in hydrogen-free, one-step catalytic fractionat

### Q08 (sg_ratio)
**Question:** How does biomass lignin S/G ratio influence aromatic monomer yield and product distribution in RCF?
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.2000 | 0.2000 | +0.0000 |
| `retrieval_recall_at_k` | 1.0000 | 1.0000 | +0.0000 |
| `retrieval_relevance` | 0.6000 | 0.6000 | +0.0000 |
| `context_preservation` | 0.4500 | 0.7500 | +0.3000 |
| `numerical_extraction_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 1.0000 | 1.0000 | +0.0000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** # How Lignin S/G Ratio Influences Aromatic Monomer Yield and Product Distribution in RCF

## 1. The Conventional (Cross-Species / Engineered) Expectation: Higher S/G → Higher Monomer Yield

**Mechanistic rationale (interpretive, from the 2016 review):** RCF is described as "very effective on hardwoods because these feedstocks typically exhibit high syringyl-to-guaiacyl (S/G) monolignol ratios, whi
- **Contextual Answer (excerpt):** Based on the provided scientific literature and experimental records, the influence of the biomass lignin syringyl/guaiacyl (S/G) ratio on aromatic monomer yield and product distribution in reductive catalytic fractionation (RCF) is characterized by both general trends across diverse feedstocks and specific contradictions observed in natural variants. 

### 1. Reported Experimental Facts & Trends


### Q09 (metal_sites_supports)
**Question:** How do metal sites and catalyst supports influence lignin depolymerization outcomes in the corpus?
**Delta Summary:** P@K +0.20 | R@K +0.25 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.2000 | +0.2000 |
| `retrieval_recall_at_k` | 0.0000 | 0.2500 | +0.2500 |
| `retrieval_relevance` | 0.0000 | 0.2250 | +0.2250 |
| `context_preservation` | 0.4500 | 0.7500 | +0.3000 |
| `numerical_extraction_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 1.0000 | 1.0000 | +0.0000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## How Metal Sites and Catalyst Supports Influence Lignin Depolymerization Outcomes

### 1. Conceptual framing in the corpus

- Heterogeneous (solid) catalysts are used in most lignin-first/hydrogenolysis cases because of easy recycling and strong operability, and their performance is attributed to **two main factors: metal sites and acid sites** [2021_sef_imp_effects_of_metal_sites_and_e2291cb3 |
- **Contextual Answer (excerpt):** Based on the provided evidence chunks and structured experiment records, the influence of metal sites and catalyst supports on lignin depolymerization outcomes can be summarized as follows:

### **1. Influence of Metal Sites**
* **Active Sites for C–O Bond Cleavage:** Metal sites serve as the main active sites to catalyze the hydrogenolysis of C–O bonds [Effects of metal sites and acid sites on th

### Q10 (reactor_and_basis)
**Question:** Compare reactor types, volumes, and yield calculation bases reported across Brienza 2023 and at least two other studies in the corpus.
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.00

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_recall_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_relevance` | 0.0000 | 0.0000 | +0.0000 |
| `context_preservation` | 0.7500 | 0.7500 | +0.0000 |
| `numerical_extraction_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 1.0000 | 1.0000 | +0.0000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Comparison of Reactor Type, Reactor Volume, and Yield Calculation Basis

### Scope note on the retrieved corpus
Of the five retrieved sources, only **three** contain any reactor-related information. Two are front-matter/authorship chunks that contain no experimental hardware or yield-basis data:
- [2022_rsc_rce_catalyst_choice_impacts_aro_ea9b8797 | 10.1039/d2re00275b | p.1 | Front Matter] — re
- **Contextual Answer (excerpt):** Based on the provided evidence chunks and structured experiment records, here is the comparison of reactor types, reactor volumes, and yield calculation bases across **Brienza 2023** and two other studies in the corpus (**Zeolite 2021** and **Nature Commun 2019**):

### 1. Brienza 2023 (*Toward a Hydrogen‐Free Reductive Catalytic Fractionation of Wheat Straw Biomass*)
* **Reactor Type:** Parr batc

## Manual Verification Checklist
- Inspect `data/eval/evaluation_results.json` to audit every retrieved chunk ID, DOI, page number, and score.
- Verify `expects_not_reported=true` items confirmed `Not Reported` instead of fabricating absent feedstocks, catalysts, solvents, or temperature series.
- Confirm yield/selectivity basis labels (`wt% on Klason lignin` vs. `wt% on dry biomass`) were never conflated.
- When scaling from 1 paper to 10–20 real PDFs, update `data/eval/ground_truth.json` against the real `data/parsed/` and `data/datasets/experiments.json` files and re-run `python -m scripts.run_evaluation`.
