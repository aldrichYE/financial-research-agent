"""Pinned public TAT-QA snapshot and label-independent question projection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

DATASET = "evalscope/TAT-QA"
REVISION = "8d64c441239133dd8042c28e0afeb52e09887b5c"
SHAS = {
    "train": "c7bf8eb0c757e57ef3db6c6146dd7e487100dac1e37e66a349813ddc4187cd65",
    "dev": "7ccea93f242ba6af13a302edafa0f910df50c36834a3ca255c77a8732c57eec3",
    "test": "478d92c377b1d66947be264e188de08c8cea6ef1551f7defc70c1d06ae35836f",
    "test_gold": "15763f73a9839009d148d35ab3371f78fc6dc67bbdd95547bcd3ecb550f52a08",
}


def file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@dataclass(frozen=True)
class DatasetContext:
    split: str
    table_uid: str
    table: list[list[str]]
    paragraphs: list[dict]
    questions: list[dict]

    @property
    def context_id(self):
        return f"tatqa:{self.split}:{self.table_uid}"

    @classmethod
    def from_raw(cls, raw, split):
        if split not in {"train", "dev", "test"}:
            raise ValueError("Unknown TAT-QA split")
        table = raw["table"]
        rows = table["table"]
        if not isinstance(table["uid"], str) or not table["uid"] or not rows:
            raise ValueError("Invalid TAT-QA table")
        if any(not isinstance(row, list) or any(not isinstance(cell, str) for cell in row) for row in rows):
            raise ValueError("Invalid TAT-QA table cells")
        paragraphs = sorted(raw["paragraphs"], key=lambda p: int(p["order"]))
        if len({int(p["order"]) for p in paragraphs}) != len(paragraphs):
            raise ValueError("Duplicate paragraph order")
        if any(not isinstance(p["text"], str) or not isinstance(p["uid"], str) or not p["uid"] for p in paragraphs):
            raise ValueError("Invalid TAT-QA paragraph")
        return cls(split, table["uid"], rows, paragraphs, raw["questions"])


def snapshot_file(directory: Path, split_file: str) -> Path:
    """Pin the public snapshot before its evidence may reach an external provider."""
    path = directory / f"tatqa_dataset_{split_file}.json"
    if file_hash(path) != SHAS[split_file]:
        raise ValueError(f"TAT-QA public snapshot hash mismatch for {split_file}")
    return path


def load_split(directory: Path, split: str) -> list[DatasetContext]:
    if split not in {"train", "dev", "test"}:
        raise ValueError("Unknown TAT-QA split")
    raw = json.loads(snapshot_file(directory, "test_gold" if split == "test" else split).read_text(encoding="utf-8"))
    contexts = [DatasetContext.from_raw(item, split) for item in raw]
    if len({c.context_id for c in contexts}) != len(contexts):
        raise ValueError("Duplicate context ID")
    if len({q["uid"] for c in contexts for q in c.questions}) != sum(len(c.questions) for c in contexts):
        raise ValueError("Duplicate question ID")
    return contexts


def public_input(context: DatasetContext, question: dict) -> dict:
    """Project the raw context and current question onto public fields only."""
    return {
        "question_id": question["uid"],
        "context_id": context.context_id,
        "question": question["question"],
        "table": context.table,
        "table_text": "\n".join(json.dumps(row, ensure_ascii=False) for row in context.table),
        "paragraphs": [
            {key: paragraph[key] for key in ("uid", "order", "text")}
            for paragraph in context.paragraphs
        ],
    }
