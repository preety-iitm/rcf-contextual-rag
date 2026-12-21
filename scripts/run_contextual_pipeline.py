"""End-to-end upgraded pipeline runner (Modules 1 -> 2 -> 6 -> 4 -> 5 verification).

Examples:
    python -m scripts.run_contextual_pipeline --paper-match brienza --qa-query "Compare H2 vs N2 wheat straw RCF monomer yields and state the yield basis."
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.contextual.contextualizer import (
    CONTEXTUAL_COLLECTION,
    contextualize_with_experiments,
    index_enriched_chunks_qdrant,
)
from src.extraction.extractor import run_two_pass_extraction, save_extracted_outputs
from src.llm.client import FreeTierLLMClient, build_default_providers
from src.rag.qa_pipeline import EvidenceGroundedQAPipeline
from src.retrieval.embeddings import BgeM3DenseEncoder
from src.retrieval.vector_store import LocalQdrantStore
from src.schemas.document import NOT_REPORTED, ParsedDocument

logger = logging.getLogger("run_contextual_pipeline")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run upgraded contextual metadata & extraction pipeline.")
    parser.add_argument("--paper-match", type=str, required=True, help="Substring matching parsed JSON filename.")
    parser.add_argument("--qa-query", type=str, default="", help="Optional verification query for Module 5 QA.")
    parser.add_argument("--recreate", action="store_true", default=True)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    settings = get_settings()
    settings.ensure_directories()

    matches = sorted(
        p for p in settings.resolved_parsed_docs_dir.glob("*.json")
        if p.name != "ingestion_manifest.json" and args.paper_match.lower() in p.name.lower()
    )
    if not matches:
        logger.error("No parsed paper matched %r in %s", args.paper_match, settings.resolved_parsed_docs_dir)
        return 1

    target_json = matches[0]
    parsed_doc = ParsedDocument.model_validate_json(target_json.read_text(encoding="utf-8"))
    logger.info("Running upgraded two-pass pipeline on %s (DOI: %s)", parsed_doc.metadata.paper_id, parsed_doc.metadata.doi)

    with FreeTierLLMClient(settings=settings, providers=build_default_providers(settings)) as llm:
        methods_card, records, pre_doc = run_two_pass_extraction(
            parsed_doc,
            settings=settings,
            llm_client=llm,
        )

        # Save Module 6 outputs
        jsonl_path, csv_path = save_extracted_outputs(records, settings.resolved_extracted_dir)
        methods_path = settings.resolved_extracted_dir / f"{parsed_doc.metadata.paper_id}_methods_card.json"
        methods_path.write_text(methods_card.model_dump_json(indent=2), encoding="utf-8")

        # Save Module 4 enriched chunks & index into local Qdrant with Qwen3-Embedding-0.6B + BM25
        enriched = contextualize_with_experiments(pre_doc, methods_card, records)
        enriched_path = settings.resolved_processed_chunks_dir / f"{parsed_doc.metadata.paper_id}_enriched_chunks.jsonl"
        with enriched_path.open("w", encoding="utf-8") as fh:
            for ch in enriched:
                fh.write(ch.model_dump_json() + "\n")

        encoder = BgeM3DenseEncoder(settings=settings)  # Uses settings.embedding_model = Qwen/Qwen3-Embedding-0.6B
        with LocalQdrantStore(settings.resolved_qdrant_path) as store:
            indexed_count, payload_idx_fields = index_enriched_chunks_qdrant(
                enriched,
                settings=settings,
                store=store,
                encoder=encoder,
                collection_name=CONTEXTUAL_COLLECTION,
                recreate=args.recreate,
            )

            qa_resp = None
            if args.qa_query:
                qa = EvidenceGroundedQAPipeline(
                    settings=settings,
                    store=store,
                    encoder=encoder,
                    llm_client=llm,
                    collection_name=CONTEXTUAL_COLLECTION,
                )
                qa_resp = qa.ask(args.qa_query, top_k=5)

    # ---------------- Verification Report ----------------
    print("\n" + "=" * 96)
    print("UPGRADED 1-PAPER VERIFICATION REPORT")
    print("=" * 96)
    print(f"Paper ID:              {parsed_doc.metadata.paper_id}")
    print(f"Title:                 {parsed_doc.metadata.title}")
    print(f"DOI:                   {parsed_doc.metadata.doi} | Year: {parsed_doc.metadata.publication_year}")
    print(f"Embedding Model:       {settings.embedding_model}")
    print(f"LLM Chain Configured:  {[(p.name, p.model) for p in build_default_providers(settings)]}")
    print(f"Chunks Indexed:        {indexed_count} (collection={CONTEXTUAL_COLLECTION})")
    print(f"Payload Index Fields:  {payload_idx_fields}")
    print(f"Experiments Extracted: {len(records)}")
    print(f"Outputs Saved:\n  - {jsonl_path}\n  - {csv_path}\n  - {methods_path}\n  - {enriched_path}")

    print("\n--- PASS 1: PAPER METHODS CARD SUMMARY ---")
    print(f"Feedstock: {methods_card.biomass_feedstock.feedstock_name} ({methods_card.biomass_feedstock.feedstock_class}), lignin={methods_card.biomass_feedstock.lignin_content_raw}, size={methods_card.biomass_feedstock.particle_size}")
    print(f"Pretreatment: applied={methods_card.pretreatment.pretreatment_applied} | {methods_card.pretreatment.technique}")
    print(f"Catalyst: {methods_card.catalyst_properties.catalyst_name} (metal={methods_card.catalyst_properties.active_metal}, support={methods_card.catalyst_properties.support_material}, loading={methods_card.catalyst_properties.metal_loading_raw})")
    print(f"Reactor: {methods_card.reactor_configuration.reactor_type} | {methods_card.reactor_configuration.operating_mode} | {methods_card.reactor_configuration.reactor_volume_raw} ({methods_card.reactor_configuration.reactor_volume_ml} mL)")
    print(f"Default Yield Basis: {methods_card.default_yield_basis}")

    print("\n--- 2 SAMPLE ENRICHED CHUNKS ---")
    tbl_sample = next((c for c in enriched if c.chunk_type == "table"), enriched[0])
    meth_sample = next((c for c in enriched if c.section == "Experimental Methods"), enriched[-1])
    for label, ch in (("TABLE/RESULTS SAMPLE", tbl_sample), ("METHODS SAMPLE", meth_sample)):
        print(f"\n[{label}] chunk_id={ch.chunk_id} | exp_ids={ch.experiment_ids[:5]}{'...' if len(ch.experiment_ids) > 5 else ''} | same_exp_bound={ch.same_experiment_bound}")
        print("  CONTEXTUAL PREFIX:\n    " + ch.contextual_prefix.replace("\n", "\n    "))
        print("  RAW TEXT (excerpt):", repr(ch.raw_text[:280]))
        print("  QDRANT PAYLOAD (filter keys):", json.dumps({
            k: ch.payload[k] for k in (
                "paper_id", "doi", "section", "feedstock_name", "pretreatment_applied",
                "active_metal", "catalyst_name", "reactor_type", "yield_basis",
            )
        }, ensure_ascii=False))

    print("\n--- 5-ROW PREVIEW: experiments_dataset.csv ---")
    df = pd.read_csv(csv_path)
    preview_cols = [
        "experiment_id", "source_element", "gas_atmosphere", "pressure_raw", "pressure_mpa",
        "temperature_raw", "temperature_c", "reaction_time_raw", "reaction_time_h",
        "solvent_composition", "acid_cocatalyst_or_additive",
        "lignin_oil_yield_raw", "monomer_yield_raw", "yield_basis",
    ]
    print(df[[c for c in preview_cols if c in df.columns]].head(5).to_string(index=False))

    print("\n--- VALIDATION & GROUNDING COUNTS ---")
    missing_doi = sum(1 for r in records if r.provenance.doi == NOT_REPORTED)
    missing_page = sum(1 for r in records if r.provenance.page_number < 1)
    missing_elem = sum(1 for r in records if r.provenance.source_element == NOT_REPORTED)
    missing_quote = sum(1 for r in records if r.provenance.verbatim_evidence == NOT_REPORTED)
    grounded_ok = sum(1 for r in records if r.provenance.grounded)
    flagged = sum(1 for r in records if r.provenance.validation_flags)
    print(f"Grounded records:      {grounded_ok}/{len(records)}")
    print(f"Missing DOI:           {missing_doi}")
    print(f"Missing Page:          {missing_page}")
    print(f"Missing Source Elem:   {missing_elem}")
    print(f"Missing Verbatim:      {missing_quote}")
    print(f"Records with flags:    {flagged}")

    if qa_resp is not None:
        print("\n--- MODULE 5 EVIDENCE-GROUNDED QA CHECK ---")
        print(f"Query: {qa_resp.query}")
        print(f"Provider: {qa_resp.llm_provider}:{qa_resp.llm_model} (cached={qa_resp.llm_cached})")
        print(f"Linked EXP_IDs: {qa_resp.linked_experiment_ids[:10]}")
        print(f"Yield bases in context: {qa_resp.distinct_yield_bases_in_context}")
        if qa_resp.basis_warning:
            print(f"Basis Warning: {qa_resp.basis_warning}")
        print("Answer:\n" + qa_resp.answer)

    print("=" * 96 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
