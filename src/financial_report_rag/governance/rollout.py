"""Gate-bound snapshot rollout with deterministic, version-pinned request routing."""
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from ..evaluation.feedback_loop import _clean_feedback
from ..ingestion.kb_lifecycle import (KnowledgeBase, _managed_pointer, _read, _write, append_kb_history,
                                     verify_snapshot_consistency)
from ..retrieval.index_identity import read_index_identity
from .telemetry import evaluate_slo, slo_thresholds, timestamp


class RolloutConflict(ValueError):
    pass


class RolloutManager:
    def __init__(self, kb_root, *, gate_store, telemetry_store, feedback_store=None, thresholds=None):
        self.kb = KnowledgeBase(kb_root)
        self.path = self.kb.root / "rollout.json"
        self.gates = gate_store
        self.telemetry = telemetry_store
        self.feedback = feedback_store
        self.thresholds = slo_thresholds(thresholds)

    def _pointer(self):
        return _managed_pointer(self.kb.root)

    def _state(self, pointer):
        state = _read(self.path) if self.path.is_file() else {}
        current = pointer["kb_version_id"] if pointer else None
        if state.get("status") == "active" and current != state["stable_version_id"]:
            # A promotion commits current.json before its rollout receipt.
            # Between the two commits, the managed pointer remains authoritative.
            if pointer and pointer.get("event") == "canary_promote" and current == state["canary_version_id"]:
                return {**state, "status": "promoted", "canary_percent": 0, "current_version_id": current}
            return {**state, "status": "superseded", "canary_percent": 0, "current_version_id": current}
        return {"status": "idle", "canary_percent": 0, **state, "current_version_id": current}

    def status(self):
        return self._state(self._pointer())

    def route(self, routing_key, explicit_version=None, *, previous_version=None):
        if explicit_version:
            return explicit_version, "pinned", None
        state = self.status()
        current = state["current_version_id"]
        if state["status"] != "active":
            return current, "default", None
        stable, canary = state["stable_version_id"], state["canary_version_id"]
        if previous_version in (stable, canary):
            version = previous_version
        else:
            digest = sha256(f"{state['rollout_id']}:{routing_key}".encode()).digest()
            slot = int.from_bytes(digest[:8], "big") % 100
            version = canary if slot < state["canary_percent"] else stable
        return version, "canary" if version == canary else "stable", state["rollout_id"]

    def select_version(self, routing_key, explicit_version=None):
        version, bucket, _ = self.route(routing_key, explicit_version)
        return version, bucket

    def _record(self, state, event, *, version=None):
        event_id = f"{state['rollout_id']}:{event}"
        append_kb_history(self.kb.root, {"event": event, "event_id": event_id,
                                        "rollout_id": state["rollout_id"], "gate_id": state["gate_id"],
                                        "kb_version_id": version or state["stable_version_id"],
                                        "canary_version_id": state["canary_version_id"], "created_at": timestamp(),
                                        "reason": state.get("reason")})

    def _gated_identity(self, candidate, stable, gate_id):
        try:
            gate = self.gates.load(gate_id)
            identity = read_index_identity(self.kb.root, kb_version=candidate)
            baseline = read_index_identity(self.kb.root, kb_version=stable)
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            raise RolloutConflict("候选版本或门禁单不可用") from exc
        if (gate.get("decision") != "pass" or gate.get("candidate_version_id") != candidate
                or gate.get("baseline_version_id") != stable or gate.get("kb_root") != str(self.kb.root)
                or gate.get("candidate_manifest_sha256") != identity["manifest_sha256"]
                or gate.get("baseline_manifest_sha256") != baseline["manifest_sha256"]):
            raise RolloutConflict("门禁单未通过或与当前候选、基线及哈希不一致")
        return identity

    def _settle(self, pointer):
        self.kb._recover_publication(pointer)
        state = self._state(pointer)
        if state["status"] in {"promoted", "rolled_back"} and state.get("rollout_id"):
            _write(self.path, state)
            event = "canary_promoted" if state["status"] == "promoted" else "canary_rolled_back"
            self._record(state, event, version=state["current_version_id"])
        return state

    def start_canary(self, candidate_version_id, canary_percent, gate_id):
        if type(canary_percent) is not int or not 1 <= canary_percent <= 100:
            raise ValueError("灰度百分比须为 1–100 的整数")
        with self.kb._writer():
            pointer = self._pointer()
            status = self._settle(pointer)
            stable = status["current_version_id"]
            if not stable or stable == candidate_version_id or status["status"] == "active":
                raise RolloutConflict("需要不同候选快照，且当前不能有进行中的灰度")
            self._gated_identity(candidate_version_id, stable, gate_id)
            current_health = self.telemetry.summarize(24, candidate_version_id, self.feedback, production_only=True)
            if evaluate_slo(current_health, self.thresholds)["status"] == "breach":
                raise RolloutConflict("候选快照最近窗口存在阻断级 SLO 违约")
            state = {"rollout_id": uuid4().hex, "gate_id": gate_id, "status": "active",
                     "stable_version_id": stable, "canary_version_id": candidate_version_id,
                     "canary_percent": canary_percent, "started_at": timestamp(), "thresholds": self.thresholds}
            _write(self.path, state)
            self._record(state, "canary_started")
            return {**state, "current_version_id": stable}

    def _review(self, state, window_hours, telemetry, feedback, thresholds):
        results = {}
        policy = state["thresholds"] if thresholds is None else slo_thresholds(thresholds)
        for bucket in ("canary", "stable"):
            summary = telemetry.summarize(window_hours, state[f"{bucket}_version_id"], feedback,
                                          rollout_id=state["rollout_id"], rollout_bucket=bucket, production_only=True)
            results[bucket] = {"summary": summary, "slo": evaluate_slo(summary, policy)}
        status = results["canary"]["slo"]["status"]
        action = "rollback" if status == "breach" else "eligible" if status == "ok" else "observe"
        return {**results, "rollout_id": state["rollout_id"], "recommended_action": action}

    def evaluate_canary_health(self, telemetry_store=None, feedback_store=None, thresholds=None, *,
                               auto_rollback=False, window_hours=24):
        with self.kb._writer():
            state = self._settle(self._pointer())
            if state["status"] != "active":
                raise RolloutConflict("当前没有活跃灰度")
            # Automatic actions and promotion always share the policy captured at start.
            if auto_rollback and thresholds is not None and slo_thresholds(thresholds) != state["thresholds"]:
                raise RolloutConflict("自动回滚须使用灰度启动时的 SLO 策略")
            review = self._review(state, window_hours, telemetry_store or self.telemetry,
                                  feedback_store or self.feedback, thresholds)
            if auto_rollback and review["recommended_action"] == "rollback":
                review["rollout"] = self._rollback(state, "canary_slo_breach")
            return review

    def _rollback(self, state, reason):
        state = {**state, "status": "rolled_back", "canary_percent": 0, "finished_at": timestamp(),
                 "reason": _clean_feedback(reason)[:500]}
        _write(self.path, state)
        self._record(state, "canary_rolled_back")
        return state

    def rollback_canary(self, reason):
        if not reason.strip():
            raise ValueError("需填写回滚原因")
        with self.kb._writer():
            state = self._settle(self._pointer())
            if state["status"] != "active":
                raise RolloutConflict("当前没有活跃灰度")
            return self._rollback(state, reason)

    def promote_canary(self, reason, *, window_hours=24):
        if not reason.strip():
            raise ValueError("需填写晋升原因")
        with self.kb._writer():
            pointer = self._pointer()
            state = self._settle(pointer)
            if state["status"] != "active":
                raise RolloutConflict("当前没有活跃灰度")
            identity = self._gated_identity(state["canary_version_id"], state["stable_version_id"], state["gate_id"])
            health = self._review(state, window_hours, self.telemetry, self.feedback, None)
            if health["recommended_action"] != "eligible":
                raise RolloutConflict("灰度 SLO 未达标或样本量不足")
            target = Path(identity["snapshot_dir"])
            counts = verify_snapshot_consistency(target)
            self.kb._publish(target, counts, event="canary_promote", previous=pointer,
                             event_id=f"{state['rollout_id']}:promote")
            state = {**state, "status": "promoted", "canary_percent": 0, "finished_at": timestamp(),
                     "reason": _clean_feedback(reason)[:500], "current_version_id": identity["kb_version_id"]}
            _write(self.path, state)
            self._record(state, "canary_promoted", version=identity["kb_version_id"])
            return state
