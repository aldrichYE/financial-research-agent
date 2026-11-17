"""MinerU cloud parsing API v4 client (token from ``MINERU_API_TOKEN``).

The API is a *parser*: it returns a zip with ``full.md``, ``layout.json``
(MinerU middle.json), ``content_list.json`` and ``model.json``.  It does not
chunk.  Download the zip, keep its hash, then feed ``layout.json`` to
``parsing.mineru.build_pages`` and the normal chunk/index pipeline.

Token handling: never pass a token in code or commit it.  Set
``MINERU_API_TOKEN`` in the environment.  Uploading a report sends it to a
third party; only do that for documents you are allowed to share.
"""

from __future__ import annotations

import io
import json
import os
import time
import http.client
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://mineru.net/api/v4"


class MineruApiError(RuntimeError):
    """Raised for a non-zero MinerU API response or malformed result."""


@dataclass
class BatchFile:
    file_name: str
    state: str
    full_zip_url: str = ""
    err_msg: str = ""


class MineruApiClient:
    def __init__(self, token: str | None = None, *, base_url: str = BASE_URL,
                 transport=None, timeout: float = 60.0):
        self.token = token or os.environ.get("MINERU_API_TOKEN", "")
        if not self.token:
            raise MineruApiError("MINERU_API_TOKEN is not set")
        self.base_url = base_url.rstrip("/")
        self.transport = transport or _urllib_transport
        self.timeout = timeout

    def _call(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "*/*",
        }
        status, raw = self.transport(method, self.base_url + path, headers=headers,
                                     data=body, timeout=self.timeout)
        if status != 200:
            raise MineruApiError(f"{method} {path} returned HTTP {status}")
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MineruApiError(f"invalid JSON from {path}") from exc
        if result.get("code") != 0:
            raise MineruApiError(f"{path}: {result.get('msg') or result}")
        return result.get("data") or {}

    def submit_file(self, pdf_path: str | Path, *, model_version: str = "vlm",
                    language: str = "ch", data_id: str | None = None,
                    page_ranges: str | None = None) -> str:
        """Apply for an upload URL, upload the PDF, return the batch id."""
        path = Path(pdf_path)
        if not path.is_file():
            raise MineruApiError(f"not a file: {path}")
        payload = {
            "files": [{"name": path.name, "data_id": data_id or path.stem}],
            "model_version": model_version,
            "language": language,
        }
        if page_ranges:
            payload["page_ranges"] = page_ranges
        data = self._call("POST", "/file-urls/batch", payload)
        batch_id = data.get("batch_id")
        urls = data.get("file_urls") or []
        if not batch_id or not urls:
            raise MineruApiError("batch upload response lacks batch_id/file_urls")
        status, body = self.transport("PUT", urls[0], headers={},
                                      data=path.read_bytes(), timeout=self.timeout)
        if status not in (200, 201):
            detail = (body or b"")[:200].decode("utf-8", "replace")
            raise MineruApiError(f"upload PUT returned HTTP {status}: {detail}")
        return str(batch_id)

    def batch_results(self, batch_id: str) -> list[BatchFile]:
        data = self._call("GET", f"/extract-results/batch/{batch_id}")
        results = []
        for item in data.get("extract_result") or []:
            results.append(BatchFile(
                file_name=str(item.get("file_name") or ""),
                state=str(item.get("state") or ""),
                full_zip_url=str(item.get("full_zip_url") or ""),
                err_msg=str(item.get("err_msg") or ""),
            ))
        return results

    def wait(self, batch_id: str, *, timeout: float = 1800, interval: float = 5) -> list[BatchFile]:
        deadline = time.monotonic() + timeout
        while True:
            results = self.batch_results(batch_id)
            states = {item.state for item in results}
            if states and states <= {"done"}:
                return results
            failed = [item for item in results if item.state == "failed"]
            if failed:
                raise MineruApiError("; ".join(item.err_msg or "parse failed" for item in failed))
            if time.monotonic() >= deadline:
                raise TimeoutError(f"MinerU batch {batch_id} did not finish in {timeout}s")
            time.sleep(interval)

    def download(self, zip_url: str, output_dir: str | Path) -> Path:
        """Download and extract a result zip; return the MinerU middle.json."""
        status, raw = self.transport("GET", zip_url, headers={}, data=None,
                                     timeout=self.timeout)
        if status != 200:
            raise MineruApiError(f"result download returned HTTP {status}")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            archive.extractall(output)
        for path in sorted(output.rglob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and "pdf_info" in payload:
                return path
        raise MineruApiError("result zip has no MinerU middle.json (pdf_info)")


def _urllib_transport(method: str, url: str, *, headers: dict, data: bytes | None,
                      timeout: float = 60.0):
    if method == "PUT":
        # urllib adds Content-Type: application/x-www-form-urlencoded when a
        # body is present, which breaks the signed OSS upload URL.  http.client
        # sends exactly the headers we pass (plus Content-Length).
        parsed = urllib.parse.urlsplit(url)
        connection_class = (http.client.HTTPSConnection if parsed.scheme == "https"
                            else http.client.HTTPConnection)
        connection = connection_class(parsed.netloc, timeout=timeout)
        path = parsed.path + (("?" + parsed.query) if parsed.query else "")
        send_headers = dict(headers or {})
        send_headers["Content-Length"] = str(len(data or b""))
        connection.request("PUT", path, body=data, headers=send_headers)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()
