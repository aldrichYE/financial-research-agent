"""Split unchanged Poppler pages and project each sent fragment onto a physical page."""
from itertools import groupby

from financial_report_rag.processing.chunker import _choose_next_start, _choose_semantic_end


def structural_chunks(pages, config, tokenize):
    size = config['chunk_size']
    overlap = config['chunk_overlap']
    for number, text in enumerate(pages, 1):
        start = 0
        while start < len(text):
            end = _choose_semantic_end(text, start, min(start + size, len(text)), size)
            piece = text[start:end]
            if piece.strip():
                yield dict(chunk_id=f'p{number:03}-c{start:05}', physical_page=number, start=start, end=end,
                           text=piece, tokens=tokenize(piece))
            if end == len(text):
                break
            start = _choose_next_start(text, start, end, overlap)

def project_parts(chunk, sent):
    groups = []
    offset = 0
    for page, segments in groupby(chunk["segments"], key=lambda segment: segment["page"]):
        text = "\n".join(segment["text"] for segment in segments)
        groups.append((page, text, offset))
        offset += len(text) + 1
    if not "\n".join(body for _, body, _ in groups).startswith(sent):
        raise ValueError("Sent prefix does not match the ordered page texts")
    return [
        {"chunk_id": chunk["chunk_id"] if len(groups) == 1 else f"{chunk['chunk_id']}#part{i}",
         "physical_page": page, "text": text[:len(sent) - offset]}
        for i, (page, text, offset) in enumerate(groups) if offset < len(sent) and text
    ]
