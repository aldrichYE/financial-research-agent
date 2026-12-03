"""Tiny local encoders exercise durable progress, cancellation and exact cache reuse."""
import contextlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from financial_rag_v3.phase2.embedding import DIM, LocalQwen, corpus_vectors, latest_progress


class Encoder:
    key = "stub-model"
    def __init__(self, action=None):
        self.calls = []
        self.action = action

    @property
    def requests(self):
        return len(self.calls)

    def encode(self, texts):
        self.calls.append(texts)
        if self.action:
            self.action(self.calls)
        result = np.zeros((len(texts), DIM), dtype="<f4")
        for n, text in enumerate(texts):
            result[n, len(text) % DIM] = 1
        return result


def exit_in_second_batch(cache):
    def stop(calls):
        if len(calls) == 2:
            os._exit(23)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        corpus_vectors(["a", "a", "bb"], Encoder(stop), cache, batch_size=1)


class EncodingProgressTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name) / "vectors.db"
        self.logs = io.StringIO()
        redirection = contextlib.redirect_stdout(self.logs)
        redirection.__enter__()
        self.addCleanup(redirection.__exit__, None, None, None)

    def events(self):
        return [json.loads(line) for line in self.logs.getvalue().splitlines()]

    def test_timeout_counts_duplicates_and_only_missing_batch_is_retried_on_resume(self):
        def fail(calls):
            if calls[-1] == ["bb"]:
                raise TimeoutError("simulated bounded request")
        texts = ["a", "bb", "a", "ccc", "bb", "bb"]
        with self.assertRaises(TimeoutError):
            corpus_vectors(texts, Encoder(fail), self.cache, batch_size=1, retries=0)
        attempt = latest_progress(self.cache)
        self.assertEqual((attempt["status"], attempt["completed_chunks"], attempt["failed_chunks"],
                          attempt["remaining_chunks"]), ("timed_out", 2, 3, 4))
        with sqlite3.connect(self.cache) as con:
            self.assertEqual(con.execute("SELECT count(*) FROM vec").fetchone(), (1,))
        next_model = Encoder()
        vectors, info = corpus_vectors(texts, next_model, self.cache, batch_size=1)
        result = latest_progress(self.cache)
        self.assertNotEqual(result["run_id"], attempt["run_id"])
        self.assertEqual(attempt["corpus_sha256"], result["corpus_sha256"])
        self.assertEqual((result["status"], result["completed_chunks"], result["reused_chunks"],
                          result["failed_chunks"], result["remaining_chunks"]), ("complete", 6, 2, 0, 0))
        self.assertEqual((next_model.calls, info["reused_cached_unique"]), ([["bb"], ["ccc"]], 1))
        np.testing.assert_array_equal(vectors[[1, 1]], vectors[[4, 5]])
        self.assertGreater(result["chunks_per_second"], 0)
        self.assertGreater(result["elapsed_seconds"], 0)
        self.assertEqual([r["completed_chunks"] for r in self.events() if r["event"] == "batch_committed"], [2, 5, 6])

    def test_transient_retry_emits_heartbeat_and_clears_failed_count(self):
        heartbeat_seen = threading.Event()
        def capture(line):
            if '"event":"heartbeat"' in line:
                heartbeat_seen.set()
            return io.StringIO.write(self.logs, line)

        def flaky(calls):
            if len(calls) == 1:
                raise ConnectionResetError("simulated")
            self.assertTrue(heartbeat_seen.wait(5))

        with patch.object(self.logs, "write", side_effect=capture):
            corpus_vectors(["x", "x"], Encoder(flaky), self.cache, heartbeat_seconds=.005)
        events = self.events()
        self.assertTrue(any(r["event"] == "heartbeat" and r["batch"] == 1 for r in events))
        retry = next(r for r in events if r["event"] == "batch_retry")
        self.assertEqual((retry["failed_chunks"], retry["completed_chunks"]), (2, 0))
        result = latest_progress(self.cache)
        self.assertEqual((result["status"], result["batch_failures"], result["failed_chunks"],
                          result["completed_chunks"], result["attempt"]), ("complete", 1, 0, 2, 2))

    def test_hard_exit_leaves_only_committed_rows_and_a_recoverable_checkpoint(self):
        worker = multiprocessing.get_context("spawn").Process(target=exit_in_second_batch, args=(self.cache,))
        worker.start()
        worker.join(20)
        self.assertEqual(worker.exitcode, 23)
        result = latest_progress(self.cache)
        self.assertEqual((result["observed_status"], result["event"], result["completed_chunks"]),
                         ("exited_without_terminal_record", "batch_started", 2))
        model = Encoder()
        corpus_vectors(["a", "a", "bb"], model, self.cache)
        self.assertEqual(model.calls, [["bb"]])
        self.assertEqual(latest_progress(self.cache)["completed_chunks"], 3)

    def test_cancellation_and_legacy_cache_without_status(self):
        with sqlite3.connect(self.cache) as con:
            con.execute("CREATE TABLE vec (model TEXT, text_sha TEXT, checksum TEXT, value BLOB, PRIMARY KEY(model,text_sha))")
        self.assertIsNone(latest_progress(self.cache))

        def cancel(calls):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            corpus_vectors(["alpha"], Encoder(cancel), self.cache)
        record = latest_progress(self.cache)
        self.assertEqual((record["status"], record["failed_chunks"], record["remaining_chunks"]), ("interrupted", 0, 1))

    def test_completely_cached_attempt_preserves_rows_and_uses_no_model_requests(self):
        texts = ["a", "bb", "a"]
        first, _ = corpus_vectors(texts, Encoder(), self.cache)
        second, info = corpus_vectors(texts, Encoder(), self.cache)
        np.testing.assert_array_equal(first, second)
        record = latest_progress(self.cache)
        self.assertEqual((info["requests"], record["reused_chunks"], record["completed_chunks"],
                          record["chunks_per_second"], record["batches"]), (0, 3, 3, 0, 0))

    def test_configured_request_timeout_reaches_transport(self):
        # Isolate the transport deadline; no weights, loopback service or external connection is used.
        from unittest.mock import Mock
        model = LocalQwen.__new__(LocalQwen)
        model.timeout = 1.75
        model.endpoint = "http://127.0.0.1:8000"
        model._http = Mock()
        model._http.open.return_value = io.BytesIO(b"{}")
        self.assertEqual(model._request("/v1/models"), {})
        self.assertEqual(model._http.open.call_args.kwargs["timeout"], 1.75)
        with self.assertRaisesRegex(ValueError, "timeout"):
            LocalQwen(timeout=float("inf"))

    def test_storage_error_rolls_back_whole_batch_and_progress(self):
        with sqlite3.connect(self.cache) as con:
            con.execute("CREATE TABLE vec (model TEXT, text_sha TEXT, checksum TEXT, value BLOB, PRIMARY KEY(model,text_sha))")
            con.execute("CREATE TRIGGER fault BEFORE INSERT ON vec WHEN (SELECT COUNT(*) FROM vec)=1 "
                        "BEGIN SELECT RAISE(ABORT,'simulated storage failure'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "simulated"):
            corpus_vectors(["a", "bb", "a"], Encoder(), self.cache, batch_size=2)
        with sqlite3.connect(self.cache) as con:
            self.assertEqual(con.execute("SELECT count(*) FROM vec").fetchone(), (0,))
        record = latest_progress(self.cache)
        self.assertEqual((record["status"], record["completed_chunks"], record["failed_chunks"]), ("failed", 0, 3))
