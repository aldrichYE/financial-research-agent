"""Prepare, generate and score the fixed TAT-QA Dev-10 Step-wise diagnostic."""

from __future__ import annotations

import importlib
import json
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from .generation.llm_client import OpenAIChatClient, OpenAIChatConfig
from .tatqa_data import DATASET, REVISION, SHAS, file_hash, load_split, public_input
from .tatqa_stepwise import REQUEST_CONFIG, interpret_response, messages

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "work/tatqa"
SCORER_COMMIT = "870accc41953dcde885aabeb963d94aabdc0fbc3"
SCORER = ROOT / "data/external" / f"tatqa-scorer-{SCORER_COMMIT}"
SCORER_SHAS = {
    "tatqa_metric.py": "2aeeac479f89f8c76300af1cc0e8d098eb86af84bc386b38b6ab4af484a6dea8",
    "tatqa_utils.py": "a84bb2f960737cf0a53733637a674cc4b20ef030a2be6a4b21dc2c4356f415ec",
    "LICENSE": "46e27ffbc49c3fd44a9595c2213f8a5f4319a81b53238e49ce1eec39e7e25662",
}
NAME = "DeepSeek + TAT-LLM Step-wise Pipeline，zero-shot，未接外部执行器"
PAIRED_NAME = "DeepSeek Flash Direct vs. TAT-LLM Step-wise, paired Dev-10"
METHODS = ("direct", "stepwise")
AUTH_FAILURES = {401, 403}
DATA = ROOT / "data/external/tatqa"
SELECTION = ROOT / "configs/tatqa/stepwise-dev10.json"
PAIRED_SELECTION = ROOT / "configs/tatqa/paired-dev10.json"
TEMPLATE = ROOT / "configs/tatqa/stepwise-prompt.txt"
TEMPLATE_SHA256 = "2e73bedd02595b3a13acbaca7cb03e4db0a31c060ebd7ae2ab441bdbac759397"
TEMPLATE_SOURCE = (
    "https://huggingface.co/datasets/next-tat/tat-llm-instructions/"
    "blob/6ccfc12b0ed481e26f7bc078edcfa01a722e13b3/README.md"
)
CODE = (
    "scripts/evaluation/evaluate_tatqa_stepwise.py",
    "src/financial_report_rag/tatqa_data.py",
    "src/financial_report_rag/tatqa_evaluation.py",
    "src/financial_report_rag/generation/__init__.py",
    "src/financial_report_rag/tatqa_stepwise.py",
    "src/financial_report_rag/generation/llm_client.py",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)


def experiment_dir(path):
    directory = path.resolve()
    if not directory.is_relative_to(BASE.resolve()) or directory == BASE.resolve():
        raise ValueError("Choose a dedicated run directory under work/tatqa")
    return directory


def official_scorer():
    for name, digest in SCORER_SHAS.items():
        if file_hash(SCORER / name) != digest:
            raise ValueError("Official TAT-QA scorer differs from the pinned upstream revision")
    for name in ("tatqa_metric", "tatqa_utils"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "__file__", None) != str(SCORER / f"{name}.py"):
            raise ValueError(f"{name} was imported from outside the pinned scorer")
    sys.path.insert(0, str(SCORER))
    try:
        return importlib.import_module("tatqa_metric").TaTQAEmAndF1
    finally:
        sys.path.remove(str(SCORER))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def code_hashes():
    return {path: file_hash(ROOT / path) for path in CODE}


def identities(rows):
    return [(row["question_id"], row["context_id"]) for row in rows]


def direct_template(stepwise_template):
    preamble, _, _ = stepwise_template.partition("### Instruction")
    _, _, context = stepwise_template.partition("### Table ")
    return preamble + """### Instruction
Answer the question directly from the supplied context. Give only the final answer line.
Separate multiple answer spans with #. Use scale none, percent, thousand, million, or billion.
Present the final answer in the format: "The answer is: {answer} #### and its corresponding scale is: {scale}"
### Table """ + context


def prepare(run_dir, data, *, paired_data=None, paired=False):
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    selection_path = PAIRED_SELECTION if paired else SELECTION
    if paired_data is not None:
        selection_path = paired_data / "selection.json"
        paired = True
    selection = read(selection_path)
    chosen = selection["selected"]
    if (len(chosen) != 10 or len({row["context_id"] for row in chosen}) != 10
            or len({row["question_id"] for row in chosen}) != 10):
        raise ValueError("Expected ten distinct questions and frozen Dev contexts")
    template = TEMPLATE.read_text(encoding="utf-8")
    if file_hash(TEMPLATE) != TEMPLATE_SHA256 or "### Response" in template or "{gold_" in template:
        raise ValueError("Unexpected content in the zero-shot prompt")
    ids = {item["question_id"] for item in chosen}
    selected = {
        q["uid"]: public_input(context, q)
        for context in load_split(data, "dev") for q in context.questions
        if q["uid"] in ids
    }
    if len(selected) != len(chosen):
        raise ValueError("Frozen selection includes unknown Dev question IDs")
    cases = [selected[item["question_id"]] for item in chosen]
    if identities(cases) != identities(chosen):
        raise ValueError("Frozen selection does not match the verified Dev snapshot")
    source_hashes = {"selection.json": file_hash(selection_path)}
    if paired_data is not None:
        input_path = paired_data / "inputs.json"
        if read(input_path) != cases:
            raise ValueError("Paired inputs differ from the public projection of the pinned Dev snapshot")
        source_hashes["inputs.json"] = file_hash(input_path)
        package_freeze = paired_data / "freeze.json"
        if package_freeze.is_file():
            frozen_files = read(package_freeze)["files_sha256"]
            if any(frozen_files.get(name) != sha for name, sha in source_hashes.items()):
                raise ValueError("Paired public files differ from the package freeze")

    receipt = {
        "name": NAME, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Given complete TAT-QA Dev context, one question per request, no retrieval",
        "branch": git("branch", "--show-current"), "dependency_commit": git("rev-parse", "HEAD"),
        "develop_commit": git("branch", "--list", "develop", "--format=%(objectname)") or None, "code_sha256": code_hashes(),
        "method": "https://arxiv.org/html/2401.13223v3#A4",
        "author_repo": "https://github.com/fengbinzhu/TAT-LLM",
        "template": {"source": TEMPLATE_SOURCE, "license": "CC BY 4.0",
                     "sha256": TEMPLATE_SHA256, "change": "Removed the complete Response section"},
        "data": {"dataset": DATASET, "split": "dev", "revision": REVISION, "sha256": SHAS["dev"],
                 "upstream": "https://github.com/NExTplusplus/TAT-QA"},
        "selection_sha256": file_hash(selection_path),
        "scorer": {"revision": SCORER_COMMIT, "sha256": SCORER_SHAS},
        "request_config": REQUEST_CONFIG, "follow_redirects": False, "python": sys.version.split()[0],
        "openai_sdk": version("openai"), "httpx": version("httpx"),
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    if paired:
        receipt.update(name=PAIRED_NAME, experiment_mode="paired",
                       scope="Complete Dev context, isolated request per method and question, no retrieval",
                       request_order="Odd questions: Direct then Step-wise. Even questions: Step-wise then Direct.",
                       max_http_attempts=20, source_public_sha256=source_hashes)
        public_selection = {"selected": [
            {"question_id": qid, "context_id": cid} for qid, cid in identities(chosen)
        ]}
        write(run_dir / "selection.json", public_selection)
        receipt["public_selection_sha256"] = file_hash(run_dir / "selection.json")
        direct_path = run_dir / "direct-prompt.txt"
        with direct_path.open("x", encoding="utf-8", newline="") as target:
            target.write(direct_template(template))
        receipt["direct_prompt_sha256"] = file_hash(direct_path)
    else:
        write(run_dir / "selection.json", selection)
    write(run_dir / "inputs.json", cases)
    with (run_dir / "prompt.txt").open("x", encoding="utf-8", newline="") as target:
        target.write(template)
    receipt["inputs_sha256"] = file_hash(run_dir / "inputs.json")
    write(run_dir / "prepare.json", receipt)
    print(f"Prepared {len(cases)} public inputs in {run_dir}")


def verified_inputs(run_dir):
    receipt = read(run_dir / "prepare.json")
    paired = receipt.get("experiment_mode") == "paired"
    files = {"inputs.json": receipt["inputs_sha256"], "prompt.txt": TEMPLATE_SHA256}
    selection_path = SELECTION
    if paired:
        selection_path = run_dir / "selection.json"
        files["selection.json"] = receipt["public_selection_sha256"]
        files["direct-prompt.txt"] = receipt["direct_prompt_sha256"]
    for file, expected in files.items():
        if file_hash(run_dir / file) != expected:
            raise ValueError(f"{file} differs from the prepared run")
    cases = read(run_dir / "inputs.json")
    if len(cases) != 10 or identities(cases) != identities(read(selection_path)["selected"]):
        raise ValueError("Inputs differ from the fixed ten-question selection")
    return receipt, cases


def request_plan(cases, paired):
    for index, case in enumerate(cases):
        order = METHODS if index % 2 == 0 else METHODS[::-1]
        for method in order if paired else (None,):
            yield case, method


class RequestArchive:
    """Archive each actual HTTP attempt and its response body, without request headers."""

    def __init__(self, api_key, max_attempts=10):
        self.api_key = api_key
        self.max_attempts = max_attempts
        self.directory = None
        self.attempts = 0

    def log_request(self, request):
        target = self.directory / "http-request.json"
        if self.attempts >= self.max_attempts or target.exists():
            raise RuntimeError(f"At most one HTTP attempt per slot and {self.max_attempts} overall")
        if request.method != "POST" or str(request.url) != REQUEST_CONFIG["base_url"] + "/chat/completions":
            raise RuntimeError("Unexpected API destination")
        body = request.content.decode("utf-8").replace(self.api_key, "[REDACTED]")
        write(target, {"method": request.method, "url": str(request.url), "body": body})
        self.attempts += 1

    def log_response(self, response):
        response.read()
        write(self.directory / "http-response.json", {
            "status_code": response.status_code,
            "body": response.text.replace(self.api_key, "[REDACTED]"),
        })


def request_case(client, archive, prompt, *, method=None):
    started = time.perf_counter()
    try:
        response = client.generate_response(prompt, response_format=REQUEST_CONFIG["response_format"],
                                           extra_body={"thinking": REQUEST_CONFIG["thinking"]})
    except Exception as exc:
        return {"status": "api_error", "error_type": type(exc).__name__,
                "http_status": getattr(exc, "status_code", None), "usage": None,
                "elapsed_seconds": time.perf_counter() - started}
    elapsed = time.perf_counter() - started
    body = response.model_dump(mode="json", exclude_unset=True)
    result = {
        **interpret_response(body, method=method),
        "elapsed_seconds": elapsed,
        "response_id": body.get("id"),
        "response_model": body.get("model"),
        "usage": body.get("usage"),
    }
    # Ensure any provider echo of the credential stays out of prediction artifacts too.
    if archive.api_key in str(result):
        return {"status": "invalid_response", "reason": "Credential-like response content redacted",
                "elapsed_seconds": elapsed, "usage": body.get("usage")}
    return result


def generate(run_dir, *, transport=None):
    import httpx

    output = run_dir / "generation"
    if output.exists():
        raise FileExistsError(f"Generation directory already exists: {output}")
    receipt, cases = verified_inputs(run_dir)
    if receipt["code_sha256"] != code_hashes() or receipt["request_config"] != REQUEST_CONFIG:
        raise ValueError("Code or request configuration changed after preparation")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY must be set in the environment")
    paired = receipt.get("experiment_mode") == "paired"
    template = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    templates = {None: template, "stepwise": template}
    if paired:
        templates["direct"] = (run_dir / "direct-prompt.txt").read_text(encoding="utf-8")
    config = {
        field: REQUEST_CONFIG[field]
        for field in ("base_url", "model", "temperature", "max_tokens", "timeout", "max_retries")
    }
    archive = RequestArchive(key, max_attempts=20 if paired else 10)
    hooks = {"request": [archive.log_request], "response": [archive.log_response]}
    output.mkdir(exist_ok=False)
    predictions = []
    stop_reason = None
    started = time.perf_counter()
    with httpx.Client(follow_redirects=False, event_hooks=hooks, transport=transport) as http:
        client = OpenAIChatClient(OpenAIChatConfig(api_key=key, **config), http_client=http)
        for number, (case, method) in enumerate(request_plan(cases, paired), 1):
            identity = {field: case[field] for field in ("question_id", "context_id")}
            if paired:
                identity["method"] = method
            archive.directory = output / f"{number:02d}"
            archive.directory.mkdir()
            previous = archive.attempts
            if stop_reason:
                result = {"status": "not_attempted", "reason": stop_reason,
                          "usage": None, "elapsed_seconds": None}
            else:
                result = request_case(client, archive, messages(templates[method], case), method=method)
                if result.get("http_status") in AUTH_FAILURES:
                    stop_reason = "Provider authentication or authorization failed"
                elif not paired and number == 1 and result["status"] == "api_error":
                    stop_reason = "First request could not establish API access"
            record = {**identity, **result, "http_attempts": archive.attempts - previous}
            write(archive.directory / "prediction.json", record)
            predictions.append(record)
            print(f"{number:02d} {identity['question_id']} {record['status']}", flush=True)
    path = output / "predictions.json"
    write(path, predictions)
    freeze = {
        "predictions_sha256": file_hash(path), "inputs_sha256": receipt["inputs_sha256"],
        "code_sha256": code_hashes(), "http_attempts": archive.attempts,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if paired:
        freeze.update(experiment_mode="paired", prepare_sha256=file_hash(run_dir / "prepare.json"))
    write(output / "freeze.json", freeze)


def metric_summary(rows):
    return {
        "count": len(rows),
        "exact_match": mean(row["exact_match"] for row in rows),
        "official_numeracy_f1": mean(row["official_numeracy_f1"] for row in rows),
        "scale_accuracy": mean(row["scale_accuracy"] for row in rows),
        "parse_success_rate": mean(row["status"] == "parsed" for row in rows),
    }


def score(run_dir, data, *, gold_file=None):
    target = run_dir / "scores.json"
    if target.exists():
        raise FileExistsError(f"Scoring file already exists: {target}")
    generation = run_dir / "generation"
    frozen = read(generation / "freeze.json")
    prediction_path = generation / "predictions.json"
    if file_hash(prediction_path) != frozen["predictions_sha256"]:
        raise ValueError("Frozen predictions hash mismatch")
    receipt, cases = verified_inputs(run_dir)
    predictions = read(prediction_path)
    paired = receipt.get("experiment_mode") == "paired"
    planned = [(case["question_id"], case["context_id"], method)
               for case, method in request_plan(cases, paired)]
    actual = [(*identity, row.get("method"))
              for identity, row in zip(identities(predictions), predictions, strict=True)]
    if actual != planned or frozen["inputs_sha256"] != receipt["inputs_sha256"]:
        raise ValueError("Frozen generation and inputs differ")
    if paired and (frozen.get("prepare_sha256") != file_hash(run_dir / "prepare.json")
                   or frozen.get("experiment_mode") != "paired"
                   or frozen["code_sha256"] != receipt["code_sha256"]):
        raise ValueError("Frozen paired generation and preparation metadata differ")
    selected_ids = {case["question_id"] for case in cases}
    golds = {
        (q["uid"], context.context_id): q
        for context in load_split(data, "dev") for q in context.questions if q["uid"] in selected_ids
    }
    if gold_file is not None:
        package_gold = read(gold_file)
        if (identities(package_gold) != identities(cases)
                or any(row["gold"] != golds[(row["question_id"], row["context_id"])]
                       for row in package_gold)):
            raise ValueError("External Gold differs from the pinned Dev labels")
    metric_type = official_scorer()
    rows = []
    for result in predictions:
        gold = golds[(result["question_id"], result["context_id"])]
        prediction = result.get("prediction", {})
        scorer = metric_type()
        scorer(gold, prediction.get("answer"), prediction.get("scale"))
        em, f1, scale, _ = scorer.get_overall_metric()
        rows.append({**result, "gold": gold, "exact_match": em,
                     "official_numeracy_f1": f1, "scale_accuracy": scale})
    statuses = Counter(row["status"] for row in rows)
    fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    usages = [row["usage"] for row in rows if row["usage"]]
    summary = {
        "name": receipt["name"], "predictions_sha256": frozen["predictions_sha256"],
        "metrics": metric_summary(rows),
        "by_gold_type": {kind: metric_summary([r for r in rows if r["gold"]["answer_type"] == kind])
                         for kind in sorted({r["gold"]["answer_type"] for r in rows})},
        "table_text": metric_summary([r for r in rows if r["gold"]["answer_from"] == "table-text"]),
        "numeric_subset": metric_summary([r for r in rows if r["gold"]["answer_type"] in {"arithmetic", "count"} or r["gold"]["derivation"]]),
        "statuses": dict(statuses),
        "http_attempts": frozen["http_attempts"], "generation_elapsed_seconds": frozen["elapsed_seconds"],
        "token_usage": {
            "cases_with_usage": len(usages),
            **{field: sum(usage[field] for usage in usages)
               if usages and all(usage.get(field) is not None for usage in usages) else None
               for field in fields},
        },
        "rows": rows,
    }
    if gold_file is not None:
        summary["external_gold_sha256"] = file_hash(gold_file)
    if paired:
        summary["by_method"] = {}
        for method in METHODS:
            method_rows = [row for row in rows if row["method"] == method]
            method_summary = {
                **metric_summary(method_rows),
                "statuses": dict(Counter(row["status"] for row in method_rows)),
                "http_attempts": sum(row["http_attempts"] for row in method_rows),
            }
            if method == "stepwise":
                method_summary["steps_complete_count"] = sum(row.get("steps_complete", False) for row in method_rows)
                method_summary["steps_complete_rate"] = method_summary["steps_complete_count"] / len(method_rows)
            summary["by_method"][method] = method_summary
    write(target, summary)
    print(f"Scored {len(rows)} rows with pinned TAT-QA scorer: {dict(statuses)}")
