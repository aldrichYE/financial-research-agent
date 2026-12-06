"""Optional local Docling PDF parser producing the native ingestion contract."""
from __future__ import annotations

import json
import os
from pathlib import Path


LAYOUT_REVISION = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
LOCAL_ASSETS = {
    "docling-project--docling-layout-heron/config.json": (3268, None),
    "docling-project--docling-layout-heron/preprocessor_config.json": (444, None),
    "docling-project--docling-layout-heron/model.safetensors":
        (171658996, "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c"),
    "docling-project--docling-models/model_artifacts/tableformer/accurate/tm_config.json": (7060, None),
    "docling-project--docling-models/model_artifacts/tableformer/accurate/tableformer_accurate.safetensors":
        (212758388, "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9"),
}


def configure_native_parser(artifacts_path):
    """Use the previously validated local layout/table assets with bounded CPU work."""
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    from .native_tables import file_hash
    root = Path(artifacts_path).resolve(strict=True)
    for name, (size, digest) in LOCAL_ASSETS.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or changed local Docling asset: {path}")
        if digest is not None and file_hash(path) != digest:
            raise ValueError(f"Local Docling asset checksum mismatch: {path}")
    import torch
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.pipeline_options import (
        LayoutObjectDetectionOptions, PdfPipelineOptions, TableFormerMode, TableStructureOptions,
    )
    torch.set_num_threads(4)
    layout = LayoutObjectDetectionOptions.from_preset("layout_heron_default")
    layout.model_spec.revision = LAYOUT_REVISION
    return PdfPipelineOptions(
        artifacts_path=root, accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU, num_threads=4),
        do_ocr=False, do_table_structure=True, enable_remote_services=False, allow_external_plugins=False,
        table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE, do_cell_matching=True),
        layout_options=layout, do_picture_classification=False, do_picture_description=False,
        do_chart_extraction=False, do_code_enrichment=False, do_formula_enrichment=False,
        extract_form_fields=False, generate_page_images=False, generate_picture_images=False,
        generate_table_images=False, generate_parsed_pages=False, use_embedded_picture_images=False,
        layout_batch_size=1, table_batch_size=1, queue_max_size=4,
    )


def parse_native_pdf(pdf_path, json_path, doc_id, *, artifacts_path, company="", pages=None):
    """Parse a real local PDF; a new parse carries no invented semantic reviews."""
    target = Path(json_path)
    if target.exists():
        raise FileExistsError(target)
    options = configure_native_parser(artifacts_path)
    from docling.datamodel.base_models import InputFormat, ConversionStatus
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from .native_tables import make_document_record
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    result = converter.convert(Path(pdf_path), raises_on_error=True)
    if result.status != ConversionStatus.SUCCESS or result.errors:
        raise ValueError(f"Docling parse is not complete: {result.status}; errors={len(result.errors)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(result.document.export_to_dict(), handle, ensure_ascii=False)
    record = make_document_record(pdf_path, target, doc_id, company=company,
                                  split="corpus", allowed_pages=pages)
    record.update(semantic_review_status="needs_review", layout_revision=LAYOUT_REVISION,
                  parser_policy="local_only_cpu_accurate_tables_no_ocr")
    return record
