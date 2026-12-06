"""Shared wiring for service, CLI and direct Streamlit governance commands."""
import json
import os
from pathlib import Path

from ..evaluation.feedback_loop import FeedbackStore
from .quality_gate import GateStore, evaluate_release_gate, export_samples_to_pool, sample_runs
from .rollout import RolloutManager
from .telemetry import OpsTelemetryStore, evaluate_slo, slo_thresholds

ROOT = Path(__file__).resolve().parents[3]


class OpsRuntime:
    def __init__(self, index_dir, *, ops_db=None, feedback=None, thresholds=None, eval_paths=None, rate_card=None):
        self.index_dir = Path(index_dir).resolve()
        self.telemetry = OpsTelemetryStore(ops_db or os.getenv("FINANCIAL_RAG_OPS_DB") or ROOT / "work/governance/ops.sqlite",
                                           rate_card=rate_card)
        self.feedback = feedback if feedback is not None else FeedbackStore(
            os.getenv("FINANCIAL_RAG_FEEDBACK_DIR") or ROOT / "work/feedback")
        self.thresholds = slo_thresholds(thresholds if thresholds is not None else
                                         json.loads(os.getenv("FINANCIAL_RAG_SLO_THRESHOLDS", "{}")))
        directory = self.telemetry.path.parent
        self.gates = GateStore(directory / "gates")
        self.pool_path = directory / "sample_pool.jsonl"
        self.rollout = RolloutManager(self.index_dir, gate_store=self.gates, telemetry_store=self.telemetry,
                                      feedback_store=self.feedback, thresholds=self.thresholds)
        configured = os.getenv("FINANCIAL_RAG_OPS_EVAL_FILES")
        self.eval_paths = (eval_paths if eval_paths is not None else configured.split(os.pathsep) if configured else
                           [ROOT / "data/eval" / f"auto_financial_{kind}_v1.jsonl" for kind in ("benchmark", "holdout")])

    def summary(self, window_hours=24, kb_version_id=None):
        summary = self.telemetry.summarize(window_hours, kb_version_id, self.feedback)
        for version, values in summary["by_kb_version"].items():
            values["slo"] = evaluate_slo({**values, "kb_version_id": version}, self.thresholds)
        return {**summary, "slo": evaluate_slo(summary, self.thresholds)}

    def samples(self, *, export=False, **kwargs):
        rows = sample_runs(self.telemetry, self.feedback, pool_path=self.pool_path, **kwargs)
        return export_samples_to_pool(rows, self.pool_path) if export else rows

    def gate(self, candidate_version_id, *, baseline_version_id=None, eval_paths=None, max_regression_count=0,
             window_hours=24):
        return evaluate_release_gate(
            self.index_dir, candidate_version_id, baseline_version_id=baseline_version_id,
            gate_store=self.gates, eval_paths=self.eval_paths if eval_paths is None else eval_paths,
            telemetry_store=self.telemetry, feedback_store=self.feedback, thresholds=self.thresholds,
            max_regression_count=max_regression_count, window_hours=window_hours,
        )
