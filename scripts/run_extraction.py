"""CLI entry point for Module 6: Two-Stage Structured Experimental Extraction.

Examples:
    # 1-paper sanity check (accepts bare filename inside data/parsed/ or full path)
    python -m scripts.run_extraction --file <paper_id>.json

    # Batch extract all parsed papers (10-20 PDFs) into data/datasets/
    python -m scripts.run_extraction
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.extraction.dataset_manager import records_to_dataframe, save_dataset
from src.extraction.experiment_extractor import ExperimentalExtractor
from src.schemas.document import ParsedDocument
from src.schemas.experiment import (
    ExperimentRecord,
    ExtractionFileSummary,
    ExtractionRunSummary,
)

logger = logging.getLogger("run_extraction")


def resolve_input_files(
    *,
    file_arg: str | None,
    input_dir: Path,
    max_papers: int,
) -> list[Path]:
    if file_arg:
        candidate = Path(file_arg)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = input_dir / file_arg
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"Parsed paper JSON not found: {candidate}")
        return [candidate.resolve()]
    if not input_dir.exists():
        return []
    files = sorted(
        p.resolve()
        for p in input_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".json"
        and p.name != "ingestion_manifest.json"
    )
    return files[:max_papers]


def _print_dataset_preview(records: list[ExperimentRecord]) -> None:
    df = records_to_dataframe(records)
    if df.empty:
        print("No experimental records extracted.")
        return
    preview_cols = [
        "run_label",
        "feedstock",
        "catalyst",
        "temperature",
        "pressure",
        "solvent",
        "reaction_time",
        "lignin_oil_yield",
        "monomer_yield",
        "monomer_yield_basis",
        "delignification",
        "source_reference",
        "page_number",
        "methods_linked_count",
        "validation_flag_count",
    ]
    present = [c for c in preview_cols if c in df.columns]
    print("\n=== Extracted Experimental Runs Preview ===")
    print(df[present].to_string(index=False))
    print("")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Module 6: Two-stage Table-First + Methods-Linking experimental extraction."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Single parsed JSON file (path or filename inside --input-dir) for 1-paper sanity check.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.resolved_parsed_docs_dir,
        help="Directory holding parsed paper JSON files (default: data/parsed).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.resolved_extracted_datasets_dir,
        help="Output directory for experiments.json / .csv / .parquet (default: data/datasets).",
    )
    parser.add_argument("--prefix", type=str, default="experiments")
    parser.add_argument("--max-papers", type=int, default=settings.corpus_max_papers)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    settings = get_settings()
    input_dir = args.input_dir if args.input_dir.is_absolute() else args.input_dir.resolve()
    output_dir = args.output_dir if args.output_dir.is_absolute() else args.output_dir.resolve()

    json_files = resolve_input_files(
        file_arg=args.file,
        input_dir=input_dir,
        max_papers=args.max_papers,
    )
    if not json_files:
        logger.warning(
            "No parsed JSON files found in %s. Run Module 1 ingestion first "
            "(python scripts/run_ingestion.py --max-papers 1).",
            input_dir,
        )
        return 0

    started_at = datetime.now(timezone.utc)
    all_records: list[ExperimentRecord] = []
    file_summaries: list[ExtractionFileSummary] = []
    errors: dict[str, str] = {}
    succeeded = 0
    failed = 0

    with ExperimentalExtractor(settings=settings, max_tokens=args.max_tokens) as extractor:
        for idx, jpath in enumerate(json_files, start=1):
            logger.info("[%d/%d] Extracting %s", idx, len(json_files), jpath.name)
            try:
                parsed_doc = ParsedDocument.model_validate_json(jpath.read_text(encoding="utf-8"))
                records, fsum = extractor.extract_paper(parsed_doc)
                all_records.extend(records)
                file_summaries.append(fsum)
                succeeded += 1
            except Exception as exc:
                logger.exception("Failed extracting %s", jpath.name)
                failed += 1
                errors[jpath.name] = f"{type(exc).__name__}: {exc}"

    json_path, csv_path, parquet_path = save_dataset(
        all_records,
        output_dir,
        prefix=args.prefix,
    )
    summary = ExtractionRunSummary(
        started_at_utc=started_at,
        finished_at_utc=datetime.now(timezone.utc),
        total_papers=len(json_files),
        succeeded=succeeded,
        failed=failed,
        total_records=len(all_records),
        output_json=str(json_path),
        output_csv=str(csv_path),
        output_parquet=str(parquet_path),
        papers=file_summaries,
        errors=errors,
    )
    manifest_path = output_dir / "extraction_manifest.json"
    manifest_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    print("\n=== Module 6 Structured Extraction Summary ===")
    print(
        f"Papers: {summary.total_papers} | Succeeded: {succeeded} | Failed: {failed} | "
        f"Total experiment rows: {summary.total_records}"
    )
    for fsum in file_summaries:
        print(
            f"  - {fsum.paper_id}: {fsum.records_extracted} runs "
            f"(tables={fsum.tables_processed}, prose_fallback={fsum.prose_fallback_used}, "
            f"methods_linked={fsum.methods_fields_linked_count}, flags={fsum.validation_flag_count}, "
            f"cache_hits={fsum.llm_cache_hits}, providers={fsum.llm_providers_used})"
        )
    if errors:
        print("Errors:", errors)
    _print_dataset_preview(all_records)
    print(f"JSON:     {json_path}")
    print(f"CSV:      {csv_path}")
    print(f"Parquet:  {parquet_path}")
    print(f"Manifest: {manifest_path}\n")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
