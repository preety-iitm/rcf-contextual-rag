# Evaluation Benchmark Report: Conventional RAG vs. Contextual RAG

> **Corpus Note:** FULL 27-PAPER CORPUS BENCHMARK (compact <=65-token prefix + Table-First ordering; 1,295 chunks in both rcf_conventional and rcf_contextual).

## Run Metadata
- **Generated (UTC):** `2026-12-19T12:28:33.211237+00:00`
- **Corpus Size:** `27` paper(s)
- **Questions Evaluated:** `10`
- **Top-K:** `5`
- **Dense Embedding Model:** `Qwen/Qwen3-Embedding-0.6B`
- **Contextual Reranker Backend:** `flashrank:ms-marco-MiniLM-L-12-v2`
- **LLM Providers Used:** `nvidia_fallback:qwen/qwen4-35b-a3b, openrouter_nemotron:nvidia/nemotron-3-ultra-550b-a55b:free`

## Executive Comparison (All 7 Metrics)

| Metric | Conventional RAG | Contextual RAG | Abs Delta | % Delta |
|---|---:|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0600 | 0.0600 | +0.0000 | +0.00% |
| `retrieval_recall_at_k` | 0.3000 | 0.2250 | -0.0750 | -25.00% |
| `retrieval_relevance` | 0.1800 | 0.1425 | -0.0375 | -20.80% |
| `context_preservation` | 0.5250 | 0.7225 | +0.1975 | +37.60% |
| `numerical_extraction_accuracy` | 0.7853 | 0.7000 | -0.0853 | -10.90% |
| `citation_accuracy` | 0.9000 | 0.9000 | +0.0000 | +0.00% |
| `faithfulness` | 0.8684 | 0.8300 | -0.0384 | -4.40% |
| `complete_experimental_context` | 0.9333 | 0.8833 | -0.0500 | -5.40% |

## Per-Question Breakdown

### Q01 (atmosphere_comparison)
**Question:** In the wheat straw H2-free RCF study (Brienza 2023), compare lignin oil yield and phenolic monomer yield under 30 bar H2 vs. 30 bar N2 at 250 °C (3 h and 6 h), stating the exact yield basis.
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_recall_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_relevance` | 0.0000 | 0.0000 | +0.0000 |
| `context_preservation` | 0.1500 | 0.4500 | +0.3000 |
| `numerical_extraction_accuracy` | 0.3824 | 0.0000 | -0.3824 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 0.7221 | 0.5500 | -0.1721 |
| `complete_experimental_context` | 0.3333 | 0.3333 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Answer

### 1. Yield basis (explicitly reported)

For the pressure/H₂-vs-N₂ comparison figure, the monomer yield basis is stated in the figure caption:

- **Phenolic monomer yield = wt% relative to the acid-insoluble lignin (AIL) content in the initial (untreated) wheat straw biomass**, determined by GC analysis of the lignin oil [2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea | 10.1002/cssc
- **Contextual Answer (excerpt):** ## 1. Yield basis (must be stated before any comparison)

| Quantity | Basis as reported in this paper |
|---|---|
| Lignin oil yield | wt% acid‑insoluble lignin (AIL) contained in the initial biomass [Toward a Hydrogen‐Free Reductive Catalytic Fractionation of Wheat Straw Biomass / Brienza 2023, 10.1002/cssc.202300103, p. 2, Figure 1, Not Reported] |
| Phenolic monomer yield | wt% initial AIL (ex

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
- **Conventional Answer (excerpt):** ## 1. Scope check: which retrieved sources actually concern sugarcane bagasse (SCB)

| Source | Feedstock | In scope? |
|---|---|---|
| 2023_catal_today_upgradation_of_sugarcan_807d7d57 | Sugarcane bagasse (RCF) [2023_catal_today_upgradation_of_sugarcan_807d7d57 \| 10.1016/j.cattod.2022.05.037 \| p.1 \| Abstract] | Yes |
| 2022_fpt_integrating_bio_oil_and_carbohy_7de23692 | Sugarcane bagasse (cata
- **Contextual Answer (excerpt):** # Sugarcane Bagasse (SCB) Valorization / RCF — Catalysts, Temperatures, Yields, and Yield Bases

**Scope note:** The corpus contains a single primary source (Catalysis Today 2023, DOI 10.1016/j.cattod.2022.05.037) addressing SCB. All other numerical material in the chunks is either (a) generic literature context about RCF, or (b) a comparison study on a *different* biomass (Eucalyptus sawdust). Th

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
- **Conventional Answer (excerpt):** ## Corpus Coverage Statement

The retrieved corpus contains **only one** experimental study of a molybdenum-based (non-noble) catalyst: an **unsupported MoS₂** catalyst used for lignin-first depolymerization of **native corn stover** in methanol [2018_rsc_advances_mos2_catalyst_lignin_f_607ed4ae | 10.1039/C7RA11947J | p.1 | Abstract; p.2 | Introduction]. No other Mo-based systems (e.g., MoO₃, Mo₂C
- **Contextual Answer (excerpt):** ## Scope of the Evidence Base

**Reported fact:** Within the provided corpus, only **one** study contains experimental data on a molybdenum-based (non-noble) catalyst for lignin depolymerization: *Lignin-first depolymerization of native corn stover with an unsupported MoS₂ catalyst* (Li et al. 2017, RSC Adv.). All other molybdenum-related content in the chunks (sulfided NiMo, CoMo, MoC₂, Ni-modifi

### Q04 (acid_cocatalysis)
**Question:** How does adding aqueous H3PO4 affect lignin oil yield and phenolic monomer yield on wheat straw at 200 °C in methanol under 30 bar N2 (Table 3, Brienza 2023)?
**Delta Summary:** P@K -0.20 | R@K -1.00 | CtxPres -0.17

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.2000 | 0.0000 | -0.2000 |
| `retrieval_recall_at_k` | 1.0000 | 0.0000 | -1.0000 |
| `retrieval_relevance` | 0.6000 | 0.0000 | -0.6000 |
| `context_preservation` | 0.7000 | 0.5250 | -0.1750 |
| `numerical_extraction_accuracy` | 0.0000 | 0.2941 | +0.2941 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 0.5500 | 0.6823 | +0.1323 |
| `complete_experimental_context` | 1.0000 | 0.5000 | -0.5000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## 1. Conditions check — important caveat before the numbers

**What the retrieved Table 3 actually states:** the caption reads "Biomass derivatives isolated in the solid and liquid fractions obtained for the H₂-free RCF of wheat straw performed in the presence or in the absence of aqueous H₃PO₄" [2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea | 10.1002/cssc.202300103 | p.9 | Table 3]. **The te
- **Contextual Answer (excerpt):** ## Short answer

**The numerical lignin‑oil and phenolic‑monomer yields for the ± aqueous H₃PO₄ comparison at 200 °C / methanol / 30 bar N₂ are NOT REPORTED in the supplied evidence.** The chunks contain only the *figure caption* and *experimental conditions* for that comparison, plus one qualitative statement about organic‑matter (OM) partitioning. In addition, the premise of the question ("Table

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
| `citation_accuracy` | 0.0000 | 1.0000 | +1.0000 |
| `faithfulness` | 0.6500 | 1.0000 | +0.3500 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Scope Caveat (read first)

**No biphasic H₂-free RCF study is present in the retrieved chunks.** None of the five retrieved passages describes a biphasic (aqueous/organic or two-liquid-phase) reactor configuration, a phase-separation step, or a biphasic solvent ratio. The only H₂-free primary dataset in the corpus is the poplar study in *2022_rsc_rce_catalyst_choice_impacts_aro_ea9b8797*, and t
- **Contextual Answer (excerpt):** # H2‑Free RCF Strategies: Cross‑Study Comparison

## 0. Corpus Coverage Flag (read first)

**No "biphasic H2‑free" study is present in the supplied evidence chunks.** The five chunks derive from only two primary sources:

| Source | Feedstock | Role in corpus |
|---|---|---|
| *Catalyst choice impacts aromatic monomer yields and selectivity in hydrogen‑free reductive catalytic fractionation*, Rsc 

### Q06 (solvent_mapping)
**Question:** In Brienza 2023 Table 2 (MeOH vs. EtOH vs. iPrOH at 30 bar N2, 250 °C, 6 h), map each solvent strictly to its own oil and phenolic monomer yields.
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.30

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.2000 | 0.2000 | +0.0000 |
| `retrieval_recall_at_k` | 1.0000 | 1.0000 | +0.0000 |
| `retrieval_relevance` | 0.6000 | 0.6000 | +0.0000 |
| `context_preservation` | 0.7000 | 1.0000 | +0.3000 |
| `numerical_extraction_accuracy` | 0.4706 | 0.7059 | +0.2353 |
| `citation_accuracy` | 1.0000 | 1.0000 | +0.0000 |
| `faithfulness` | 0.7618 | 0.8677 | +0.1059 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## 1. Verification of the stated reaction conditions — FLAG

The retrieved Table 2 chunk contains only two condition columns: "Experimental conditions [a] / Solvent" and "Experimental conditions [a] / Time [h]" [2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea | 10.1002/cssc.202300103 | p.6 | Table 2]. **Footnote [a], which would define the gas pressure, temperature, catalyst loading and reactor 
- **Contextual Answer (excerpt):** **Mapping of solvents to oil and phenolic monomer yields at 30 bar N₂, 250 °C, 6 h (Table 2, Brienza 2023)**  

| Solvent | Oil yield (wt % of initial acid‑insoluble lignin) | Phenolic monomer yield (wt % of initial acid‑insoluble lignin) | Yield basis | EXP_ID |
|---------|---------------------------------------------------|---------------------------------------------------------------|---------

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

Within the retrieved corpus, **only one paper reports quantitative yield data for a metal–acid bifunctional RCF catalyst** (WZr-supported metals), and **no quantitative yield or selectivity data are reported for zeolite-assisted fractionation** — the zeolite content appears only as a qualitative mechanistic comparison in an introduction.

---

## 1. Metal–Acid Bifunctional Cataly
- **Contextual Answer (excerpt):** # Zeolite‑Assisted and Metal–Acid Bifunctional Catalysts in RCF: What the Corpus Actually Reports

**Scope caveat up front:** the retrieved chunks contain **only three numerical yield/activity values** relevant to this question, and they sit on **three different, non‑commensurable yield bases**. The two β‑zeolite chunks (Evidence 1 and Evidence 3) are the *same* paper (DOI 10.1002/cssc.202101157, 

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

## 1. Bottom Line from the Provided Sources

The retrieved evidence supports a **split conclusion**:

- **Across species and across genetically modified lines**, higher S/G is *generally associated* with higher monomer yield, and this is attributed mechanistically to a higher proportion of cleavable β-O-4 lin
- **Contextual Answer (excerpt):** **Reported experimental findings**

**1. Monomer yield vs. S/G ratio**  
- **Across diverse species and genetically modified lines** (literature compilation in the 2019 Nature Communications paper):  
  - Birch lignin (S/G = 3) → 50 C‑mol% monomer yield (RCF at 523 K) [Differences in S/G ratio in natural poplar variants do not predict catalytic depolymerization monomer yields / 2019, 10.1038/s4146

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
- **Conventional Answer (excerpt):** ## Answer: Influence of Metal Sites and Catalyst Supports on Lignin Depolymerization Outcomes

### 1. Framing of the two design variables (metal site vs. support)

The corpus frames heterogeneous lignin-first/hydrogenolysis catalysis as being governed by **two main factors: metal sites and acid sites** [2021_sef_imp_effects_of_metal_sites_and_e2291cb3 | 10.1039/D1SE01403J | p.1 | Introduction]. Wi
- **Contextual Answer (excerpt):** **Metal sites** are the primary active centers for cleaving lignin C–O bonds via hydrogenolysis. The corpus shows that the choice of metal strongly affects both monomer yield and product distribution:

- On a WZr support, **Ru** gave the highest total monomer yield (18.6 wt% at 250 °C, yield basis: weight of reactant) [Metal/acid bifunctional catalysts for the reductive catalytic fractionation of 

### Q10 (reactor_and_basis)
**Question:** Compare reactor types, volumes, and yield calculation bases reported across Brienza 2023 and at least two other studies in the corpus.
**Delta Summary:** P@K +0.00 | R@K +0.00 | CtxPres +0.00

| Metric | Conventional | Contextual | Delta |
|---|---:|---:|---:|
| `retrieval_precision_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_recall_at_k` | 0.0000 | 0.0000 | +0.0000 |
| `retrieval_relevance` | 0.0000 | 0.0000 | +0.0000 |
| `context_preservation` | 0.7500 | 0.7500 | +0.0000 |
| `numerical_extraction_accuracy` | 1.0000 | 0.0000 | -1.0000 |
| `citation_accuracy` | 1.0000 | 0.0000 | -1.0000 |
| `faithfulness` | 1.0000 | 0.2000 | -0.8000 |
| `complete_experimental_context` | 1.0000 | 1.0000 | +0.0000 |

- **Conventional Judge Note:** Multi-paper 27-PDF eval (conventional)
- **Contextual Judge Note:** Multi-paper 27-PDF eval (contextual)
- **Conventional Answer (excerpt):** ## Comparison of Reactor Type, Reactor Volume, and Yield Calculation Basis

### Summary Table

| Study (paper_id) | Reactor type | Reactor volume | Biomass / solvent loading | Yield calculation basis |
|---|---|---|---|---|
| **Brienza 2023** [2023_chemsuschem_2023_brienza_toward_a_h_80cbf5ea \| 10.1002/cssc.202300103 \| p.12 \| Experimental Methods] | 300 mL **Parr batch reactor** (Parr Instrumen
- **Contextual Answer (excerpt):** # Reactor Types, Volumes, and Yield Calculation Bases — Cross-Study Comparison

## 0. Data Availability Statement (read first)

The provided corpus contains **three distinct studies** with reactor/hardware information:

| Study | Reactor data present? | Yield-basis data present? |
|---|---|---|
| Brienza 2023 (wheat straw, hydrogen-free RCF) | Yes (full) | Yes (multiple bases) |
| β-Zeolite flow-t

## Manual Verification Checklist
- Inspect `data/eval/evaluation_results.json` to audit every retrieved chunk ID, DOI, page number, and score.
- Verify `expects_not_reported=true` items confirmed `Not Reported` instead of fabricating absent feedstocks, catalysts, solvents, or temperature series.
- Confirm yield/selectivity basis labels (`wt% on Klason lignin` vs. `wt% on dry biomass`) were never conflated.
- When scaling from 1 paper to 10–20 real PDFs, update `data/eval/ground_truth.json` against the real `data/parsed/` and `data/datasets/experiments.json` files and re-run `python -m scripts.run_evaluation`.
