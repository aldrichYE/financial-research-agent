"""Gold-independent input and output adapters for TAT-LLM zero-shot TAT-QA."""

from __future__ import annotations

import re

SCALES = {"", "thousand", "million", "billion", "percent"}

REQUEST_CONFIG = {
    "model": "deepseek-flash", "base_url": "https://api.deepseek.com",
    "temperature": 0.0, "max_tokens": 2048, "timeout": 45, "max_retries": 0,
    "response_format": {"type": "text"}, "thinking": {"type": "disabled"},
}
QUESTION_TYPES = {"single span", "multiple spans", "count", "arithmetic"}
INPUT_FIELD = re.compile(r"\{(table|text|question)\}")
STEP = re.compile(r"\s*\|\s*([1-5])\s*\|\s*(.*?)\s*\|\s*")
FINAL_ANSWER = re.compile(
    r"\s*(?:\*\*)?The answer is:\s*(?:\*\*)?\s*(.+?)\s*####\s*"
    r"(?:\*\*)?and its corresponding scale is:\s*(?:\*\*)?\s*(.+?)\s*",
    re.IGNORECASE,
)


def messages(template: str, case: dict) -> list[dict[str, str]]:
    fields = {
        "table": "\n" + case["table_text"],
        "text": "\n" + "\n\n".join(paragraph["text"] for paragraph in case["paragraphs"]),
        "question": "\n" + case["question"],
    }
    content = INPUT_FIELD.sub(lambda match: fields[match[1]], template)
    return [{"role": "user", "content": content}]


def strip_markup(text: str) -> str:
    for marker in ("**", "`"):
        if text.startswith(marker) and text.endswith(marker) and len(text) > 2 * len(marker):
            return text[len(marker):-len(marker)].strip()
    return text


def final_prediction(lines: list[str]) -> dict:
    final_lines = [match.groups() for line in lines if (match := FINAL_ANSWER.fullmatch(line))]
    if len(final_lines) != 1:
        raise ValueError("Expected one final answer and scale line")
    answer, scale = final_lines[0]
    values = [strip_markup(part.strip()) for part in answer.split("#")]
    if not all(values):
        raise ValueError("Empty answer span")
    scale = strip_markup(scale.rstrip(".").strip()).casefold()
    if scale not in (SCALES - {""}) | {"none"}:
        raise ValueError("Unknown predicted scale")
    return {"answer": values, "scale": "" if scale == "none" else scale}


def output_steps(lines: list[str]) -> tuple[dict[str, str], set[str]]:
    steps = {}
    duplicates = set()
    for line in lines:
        if match := STEP.fullmatch(line):
            number, output = match.groups()
            if number in steps:
                duplicates.add(number)
            steps[number] = output
    return steps, duplicates


def parse_prediction(text: str) -> dict:
    """Preserve the original single-method checks for historical replay."""
    lines = text.splitlines()
    steps, duplicates = output_steps(lines)
    if duplicates:
        raise ValueError("Duplicate step")
    if steps.keys() != {"1", "2", "3", "4", "5"}:
        raise ValueError("Expected five output steps")
    prediction = final_prediction(lines)
    question_type = strip_markup(steps["1"]).casefold()
    if question_type not in QUESTION_TYPES:
        raise ValueError("Unknown predicted question type")
    return {**prediction, "question_type": question_type, "steps": steps}


def paired_step_report(lines: list[str]) -> tuple[dict, dict]:
    steps, duplicates = output_steps(lines)
    steps = {number: value for number, value in steps.items()
             if number not in duplicates and strip_markup(value).strip()}
    missing = [number for number in range(1, 6) if str(number) not in steps]
    question_type = strip_markup(steps.get("1", "")).casefold()
    valid_type = question_type in QUESTION_TYPES
    return (
        {"steps": steps, "question_type": question_type if valid_type else None},
        {"steps_complete": not missing and valid_type, "missing_steps": missing,
         "duplicate_steps": sorted(int(number) for number in duplicates)},
    )


def interpret_response(response: dict, *, method: str | None = None) -> dict:
    step_report = {"steps_complete": False, "missing_steps": list(range(1, 6)), "duplicate_steps": []} if method == "stepwise" else {}
    choices = response.get("choices") or []
    if len(choices) != 1:
        return {**step_report, "status": "invalid_response", "reason": "Expected one API choice"}
    choice = choices[0]
    finish = choice.get("finish_reason")
    content = (choice.get("message") or {}).get("content")
    lines = content.splitlines() if isinstance(content, str) else []
    step_prediction = {}
    if method == "stepwise":
        step_prediction, step_report = paired_step_report(lines)
    if finish != "stop":
        status = "truncated" if finish == "length" else "invalid_response"
        return {**step_report, "status": status, "finish_reason": finish}
    try:
        prediction = parse_prediction(content or "") if method is None else final_prediction(lines)
    except ValueError as exc:
        return {**step_report, "status": "parse_error", "reason": str(exc), "finish_reason": finish}
    return {**step_report, "status": "parsed", "prediction": {**prediction, **step_prediction},
            "finish_reason": finish}
