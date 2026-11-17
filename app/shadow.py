"""Shadow evaluation: score a candidate classifier against the live version.

A shadow evaluation borrows *one idle model slot* for a candidate process and
mirrors newly admitted ``/infer`` requests to it.  The official response is
never delayed by, and never depends on, the candidate:

* the official worker call is started first and the mirror probe runs in a
  separate task;
* every probe error is recorded as "uncomparable" and swallowed;
* the sample is compared only from the two *actual* worker results, so a
  client timeout or disconnect on the official request does not lose the
  sample -- the shielded official call still finishes and reports its label.

Lifecycle::

    starting --load+smoke test ok--> running --limit reached / stop /
                                            active version changed /
                                            shadow process exited
                                         --> settling --all samples settled
                                                     --> completed

The slot stays owned by the shadow process until that OS process has actually
exited; ``release_shadow_slot`` is only called with ``process_exited=True``
after ``stop()`` + ``wait_exit()`` succeeded.  Because the shadow slot is
reserved from the same two-slot registry as model versions, the machine can
never exceed two model processes.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import httpx

from app.models import ModelValidationError, load_model, save_artifact, validate_artifact
from app.process_manager import (
    NoActiveModel,
    NoCapacity,
    Registry,
    ShadowConflict,
    WorkerHandle,
)

STATE_RUNNING = "running"
STATE_SETTLING = "settling"
STATE_COMPLETED = "completed"
STATE_FAILED = "failed"

REASON_SAMPLE_LIMIT = "sample_limit_reached"
REASON_STOPPED = "stopped_by_operator"
REASON_ACTIVE_CHANGED = "active_version_changed"
REASON_SHADOW_EXITED = "shadow_process_exited"
REASON_SHUTDOWN = "api_shutting_down"
REASON_PREEMPTED = "preempted_by_model_swap"

OUTCOME_PENDING = "pending"
OUTCOME_AGREE = "agree"
OUTCOME_DISAGREE = "disagree"
OUTCOME_UNCOMPARABLE = "uncomparable"

UNCOMPARABLE_OFFICIAL_ERROR = "official_error"
UNCOMPARABLE_CANDIDATE_ERROR = "candidate_error"
UNCOMPARABLE_SETTLE_TIMEOUT = "not_settled_before_timeout"

# Keep per-request records bounded even for a very large sample limit.
SAMPLE_DETAIL_LIMIT = 1000
EVENT_LOG_LIMIT = 100


class ShadowRequestError(ValueError):
    """The candidate is not eligible for a shadow evaluation."""


@dataclass
class SampleRecord:
    seq: int
    inference_id: str
    features: List[float]
    admitted_at: float
    official_recorded: bool = False
    official_label: Optional[str] = None
    official_score: Optional[float] = None
    official_elapsed_ms: Optional[float] = None
    official_error: Optional[str] = None
    candidate_recorded: bool = False
    candidate_label: Optional[str] = None
    candidate_score: Optional[float] = None
    candidate_elapsed_ms: Optional[float] = None
    candidate_error: Optional[str] = None
    settled: bool = False
    outcome: str = OUTCOME_PENDING
    comparison_reason: Optional[str] = None

    def view(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "inference_id": self.inference_id,
            "outcome": self.outcome,
            "comparison_reason": self.comparison_reason,
            "official_label": self.official_label,
            "official_score": self.official_score,
            "official_elapsed_ms": self.official_elapsed_ms,
            "official_error": self.official_error,
            "candidate_label": self.candidate_label,
            "candidate_score": self.candidate_score,
            "candidate_elapsed_ms": self.candidate_elapsed_ms,
            "candidate_error": self.candidate_error,
            "admitted_at": self.admitted_at,
        }


class ShadowSample:
    """One mirrored request; settles once both sides actually returned."""

    def __init__(self, evaluation: "ShadowEvaluation", record: SampleRecord) -> None:
        self.evaluation = evaluation
        self.record = record

    # -- outcomes -------------------------------------------------------
    def official_done(
        self,
        label: Optional[str],
        score: Optional[float],
        elapsed_ms: Optional[float],
        error: Optional[str] = None,
    ) -> None:
        rec = self.record
        if rec.official_recorded:
            return
        rec.official_recorded = True
        rec.official_label = label
        rec.official_score = score
        rec.official_elapsed_ms = elapsed_ms
        rec.official_error = error
        self._maybe_settle()

    def candidate_done(
        self,
        label: Optional[str],
        score: Optional[float],
        elapsed_ms: Optional[float],
        error: Optional[str] = None,
    ) -> None:
        rec = self.record
        if rec.candidate_recorded:
            return
        rec.candidate_recorded = True
        rec.candidate_label = label
        rec.candidate_score = score
        rec.candidate_elapsed_ms = elapsed_ms
        rec.candidate_error = error
        self._maybe_settle()

    def _maybe_settle(self) -> None:
        rec = self.record
        if rec.settled or not (rec.official_recorded and rec.candidate_recorded):
            return
        if rec.official_error:
            outcome, reason = OUTCOME_UNCOMPARABLE, UNCOMPARABLE_OFFICIAL_ERROR
        elif rec.candidate_error:
            outcome, reason = OUTCOME_UNCOMPARABLE, UNCOMPARABLE_CANDIDATE_ERROR
        elif rec.official_label is None or rec.candidate_label is None:
            outcome, reason = OUTCOME_UNCOMPARABLE, UNCOMPARABLE_OFFICIAL_ERROR
        elif rec.official_label == rec.candidate_label:
            outcome, reason = OUTCOME_AGREE, None
        else:
            outcome, reason = OUTCOME_DISAGREE, "labels_differ"
        self.evaluation._sample_settled(self, outcome, reason)


class ShadowEvaluation:
    """In-memory state for one evaluation.  Mutated only on the API event loop."""

    def __init__(
        self,
        evaluation_id: str,
        candidate_version: str,
        baseline_version: str,
        sample_limit: int,
        slot_id: str,
        handle: WorkerHandle,
        artifact_path: str,
    ) -> None:
        self.id = evaluation_id
        self.candidate_version = candidate_version
        self.baseline_version = baseline_version
        self.sample_limit = sample_limit
        self.slot_id = slot_id
        self.handle = handle
        self.artifact_path = artifact_path

        self.state = STATE_RUNNING
        self.termination_reason: Optional[str] = None
        self.termination_detail: Optional[str] = None
        self.created_at = time.time()
        self.started_at = time.time()
        self.finished_at: Optional[float] = None

        self.admitted = 0
        self.settled = 0
        self.agreed = 0
        self.disagreed = 0
        self.uncomparable = 0
        self.official_ok = 0
        self.official_errors = 0
        self.candidate_ok = 0
        self.candidate_errors = 0
        self.uncomparable_reasons: Counter[str] = Counter()
        self.records: List[SampleRecord] = []
        self.samples_truncated = False

        self.pending = 0
        self.process_exited = False
        self.slot_released = False
        self.events: List[Dict[str, Any]] = []
        self._probe_tasks: Set[asyncio.Task] = set()
        self._settled_event = asyncio.Event()
        self._settled_event.set()
        self.finalizer: Optional[asyncio.Task] = None
        self.manager: Optional["ShadowManager"] = None
        self.log("evaluation_started", baseline=self.baseline_version)

    # -- observability ---------------------------------------------------
    def log(self, event: str, **detail: Any) -> None:
        self.events.append({"at": time.time(), "event": event, **detail})
        if len(self.events) > EVENT_LOG_LIMIT:
            del self.events[: len(self.events) - EVENT_LOG_LIMIT]

    def view(self) -> Dict[str, Any]:
        decision_total = self.agreed + self.disagreed
        return {
            "id": self.id,
            "state": self.state,
            "candidate_version": self.candidate_version,
            "baseline_version": self.baseline_version,
            "sample_limit": self.sample_limit,
            "admitted": self.admitted,
            "settled": self.settled,
            "pending": self.pending,
            "agreed": self.agreed,
            "disagreed": self.disagreed,
            "uncomparable": self.uncomparable,
            "official_ok": self.official_ok,
            "official_errors": self.official_errors,
            "candidate_ok": self.candidate_ok,
            "candidate_errors": self.candidate_errors,
            "agreement_rate": (
                round(self.agreed / decision_total, 6) if decision_total else None
            ),
            "uncomparable_reasons": dict(self.uncomparable_reasons),
            "termination_reason": self.termination_reason,
            "termination_detail": self.termination_detail,
            "slot_id": self.slot_id,
            "pid": self.handle.pid,
            "process_exited": self.process_exited,
            "slot_released": self.slot_released,
            "samples": [r.view() for r in self.records[:SAMPLE_DETAIL_LIMIT]],
            "samples_truncated": self.samples_truncated,
            "events": list(self.events),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    # -- admission -------------------------------------------------------
    def try_admit(self, version: str, features: List[float], inference_id: str) -> Optional[ShadowSample]:
        """Mirror one newly admitted official request, if sampling is active.

        Runs synchronously on the event loop, so the limit cannot be exceeded
        by concurrent requests.
        """
        if self.state != STATE_RUNNING or version != self.baseline_version:
            return None
        if self.admitted >= self.sample_limit:
            return None
        self.admitted += 1
        seq = self.admitted
        rec = SampleRecord(
            seq=seq,
            inference_id=inference_id,
            features=list(features),
            admitted_at=time.time(),
        )
        if len(self.records) < SAMPLE_DETAIL_LIMIT:
            self.records.append(rec)
        else:
            # Only the aggregate counters remain for this request; mark the
            # truncation so a caller knows the detail list is not exhaustive.
            self.samples_truncated = True
        self.pending += 1
        self._settled_event.clear()
        sample = ShadowSample(self, rec)
        self.log("sample_admitted", seq=seq, inference_id=inference_id)
        if self.admitted >= self.sample_limit:
            # Last allowed sample is admitted; do not take another one.
            self._stop_sampling(REASON_SAMPLE_LIMIT, f"sample limit {self.sample_limit} reached")
        return sample

    def _sample_settled(self, sample: ShadowSample, outcome: str, reason: Optional[str]) -> None:
        rec = sample.record
        if rec.settled:
            return
        rec.settled = True
        rec.outcome = outcome
        rec.comparison_reason = reason
        self.pending = max(0, self.pending - 1)
        self.settled += 1
        if rec.official_error:
            self.official_errors += 1
        else:
            self.official_ok += 1
        if rec.candidate_error:
            self.candidate_errors += 1
        else:
            self.candidate_ok += 1
        if outcome == OUTCOME_AGREE:
            self.agreed += 1
        elif outcome == OUTCOME_DISAGREE:
            self.disagreed += 1
        else:
            self.uncomparable += 1
            self.uncomparable_reasons[reason or "unknown"] += 1
        if self.pending == 0:
            self._settled_event.set()

    def force_settle_pending(self, reason: str) -> int:
        """Count still-running samples as uncomparable and stop waiting."""
        count = 0
        for rec in self.records:
            if not rec.settled:
                rec.settled = True
                rec.outcome = OUTCOME_UNCOMPARABLE
                rec.comparison_reason = reason
                self.settled += 1
                self.uncomparable += 1
                self.uncomparable_reasons[reason] += 1
                count += 1
        # Records beyond SAMPLE_DETAIL_LIMIT are still counted, but their
        # details were never retained; account for them without details.
        if self.pending > count:
            missing = self.pending - count
            self.settled += missing
            self.uncomparable += missing
            self.uncomparable_reasons[reason] += missing
        self.pending = 0
        self._settled_event.set()
        return count

    # -- stop ------------------------------------------------------------
    def _stop_sampling(self, reason: str, detail: Optional[str] = None) -> None:
        if self.state in (STATE_COMPLETED, STATE_FAILED):
            return
        if self.termination_reason is None:
            self.termination_reason = reason
            self.termination_detail = detail
            self.log("stop_sampling", reason=reason, detail=detail)
        elif detail and detail not in (self.termination_detail or ""):
            # Keep the original cause, append later observations.
            self.termination_detail = f"{self.termination_detail}; {detail}"
            self.log("stop_detail_added", reason=reason, detail=detail)
        if self.state == STATE_RUNNING:
            self.state = STATE_SETTLING
            self.log("settling", pending=self.pending)
            # Sampling just stopped; drive the stop -> settle -> stop process ->
            # release sequence even if no further request calls admit().
            if self.manager is not None:
                self.manager._ensure_finalizer(self)

    def request_stop(self, reason: str, detail: Optional[str] = None) -> bool:
        if self.state in (STATE_COMPLETED, STATE_FAILED):
            return False
        self._stop_sampling(reason, detail)
        return True


class ShadowManager:
    """Owns shadow evaluations, their worker processes and mirrored probes."""

    def __init__(
        self,
        registry: Registry,
        client_getter: Any,
        staging_dir: Any,
        work_dir: Any,
        probe_timeout_seconds: float = 30.0,
        settle_timeout_seconds: float = 60.0,
        max_probe_concurrency: int = 32,
        retention: int = 100,
    ) -> None:
        self.registry = registry
        self._client_getter = client_getter
        self.staging_dir = staging_dir
        self.work_dir = work_dir
        self.probe_timeout_seconds = probe_timeout_seconds
        self.settle_timeout_seconds = settle_timeout_seconds
        self._probe_sem = asyncio.Semaphore(max_probe_concurrency)
        self._evaluations: Dict[str, ShadowEvaluation] = {}
        self._tasks: Set[asyncio.Task] = set()
        self._monitor: Optional[asyncio.Task] = None
        self._closing = False
        self._retention = retention

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._monitor = asyncio.create_task(self._monitor_loop())

    async def shutdown(self) -> None:
        self._closing = True
        if self._monitor is not None:
            self._monitor.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._monitor
            self._monitor = None
        active = [e for e in self._evaluations.values() if e.state in (STATE_RUNNING, STATE_SETTLING)]
        for ev in active:
            ev.request_stop(REASON_SHUTDOWN, "API process is shutting down")
            self._ensure_finalizer(ev)
        pending = [ev.finalizer for ev in active if ev.finalizer is not None]
        if pending:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True), timeout=15.0
                )
        # Fail-safe: make sure no shadow process survives this API process.
        for ev in active:
            if ev.handle is not None:
                await asyncio.to_thread(ev.handle.stop, 5.0)
                exited = await asyncio.to_thread(ev.handle.wait_exit, 5.0)
                if exited:
                    ev.process_exited = True
                    with contextlib.suppress(Exception):
                        ev.slot_released = self.registry.release_shadow_slot(
                            ev.slot_id, ev.id, process_exited=True
                        )
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            with contextlib.suppress(Exception):
                await asyncio.gather(*self._tasks, return_exceptions=True)

    # -- creation --------------------------------------------------------
    def _baseline_contract(self) -> Dict[str, Any]:
        """Read feature width + label set from the currently active version."""
        snapshot = self.registry.snapshot()
        active = snapshot["active_version"]
        if active is None:
            raise NoActiveModel("no model is active; a shadow evaluation needs a baseline")
        info = snapshot["versions"].get(active)
        if info is None:
            raise NoActiveModel(f"active version {active!r} is missing from the registry")
        n_features = info.get("n_features")
        labels = info.get("labels")
        # Fallback for models activated before labels were recorded.
        if n_features is None or labels is None:
            path = Path(self.staging_dir).parent / "models" / f"{active}.json"
            try:
                model = load_model(str(path), version=active)
            except ModelValidationError as exc:
                raise ShadowRequestError(
                    f"cannot read the active model contract for {active!r}: {exc}"
                ) from exc
            n_features = model.n_features
            labels = list(model.labels)
        return {
            "active_version": active,
            "n_features": int(n_features),
            "labels": list(labels),
            "label_set": set(labels),
        }

    async def create(
        self,
        version: str,
        weights: List[List[float]],
        bias: List[float],
        labels: List[str],
        sample_limit: int,
        test_features: Optional[List[float]] = None,
        slow_load_ms: int = 0,
        expected_active_version: Optional[str] = None,
    ) -> ShadowEvaluation:
        """Validate, load and start one shadow evaluation.

        Raises ``ShadowRequestError`` (400/422-class), ``NoActiveModel`` (409),
        ``NoCapacity`` (429) or ``ShadowConflict`` (409).
        """
        try:
            weights_arr, _bias_arr, labels_list = validate_artifact(
                {"weights": weights, "bias": bias, "labels": labels}
            )
        except ModelValidationError as exc:
            raise ShadowRequestError(f"invalid candidate artifact: {exc}") from exc
        candidate_features = int(weights_arr.shape[1])
        candidate_label_set = set(labels_list)

        baseline = self._baseline_contract()
        if expected_active_version is not None and expected_active_version != baseline["active_version"]:
            raise ShadowConflict(
                f"expected active version {expected_active_version!r}, but the active "
                f"version is {baseline['active_version']!r}"
            )
        if version == baseline["active_version"]:
            raise ShadowConflict(
                f"candidate version {version!r} is the active version; use a new id"
            )
        existing = self.registry.version_info(version)
        if existing is not None:
            raise ShadowConflict(
                f"version id {version!r} is already used by the model registry "
                f"({existing['state']}); use a new id"
            )
        if any(e.candidate_version == version and e.state in (STATE_RUNNING, STATE_SETTLING)
               for e in self._evaluations.values()):
            raise ShadowConflict(f"a shadow evaluation for {version!r} is already running")
        if candidate_features != baseline["n_features"]:
            raise ShadowRequestError(
                f"candidate has {candidate_features} features, active version "
                f"{baseline['active_version']!r} expects {baseline['n_features']}"
            )
        if candidate_label_set != baseline["label_set"]:
            missing = sorted(baseline["label_set"] - candidate_label_set)
            extra = sorted(candidate_label_set - baseline["label_set"])
            raise ShadowRequestError(
                "candidate label set must match the active version exactly "
                f"(missing={missing}, extra={extra})"
            )

        # Reserve the process slot before starting anything.  No waiting: if
        # the machine is full the request is refused, the active version and
        # any draining process are untouched.
        evaluation_id = "shadow-" + uuid.uuid4().hex[:12]
        slot_id = self.registry.reserve_shadow_slot(evaluation_id, version)

        artifact_path = self.staging_dir / f"shadow-{version}-{uuid.uuid4().hex[:12]}.json"
        if test_features is not None and len(test_features) != candidate_features:
            self._release_without_process(evaluation_id, slot_id)
            raise ShadowRequestError(
                f"test_features must have {candidate_features} values, got {len(test_features)}"
            )
        try:
            save_artifact(
                str(artifact_path),
                version,
                {"weights": weights, "bias": bias, "labels": labels},
            )
        except (OSError, ModelValidationError) as exc:
            self._release_without_process(evaluation_id, slot_id)
            raise ShadowRequestError(f"cannot stage candidate artifact: {exc}") from exc

        try:
            handle = WorkerHandle(
                slot_id=slot_id,
                version=version,
                model_path=str(artifact_path),
                work_dir=str(self.work_dir),
            )
        except OSError as exc:
            self._release_without_process(evaluation_id, slot_id)
            with contextlib.suppress(FileNotFoundError):
                artifact_path.unlink()
            raise ShadowRequestError(f"cannot create candidate work dir: {exc}") from exc
        try:
            handle.spawn(slow_load_ms=slow_load_ms)
            self.registry.set_shadow_pid(slot_id, evaluation_id, handle.pid or -1)
            load_timeout = 30.0 + max(0, slow_load_ms) / 1000.0
            ready = await asyncio.to_thread(handle.wait_ready, load_timeout)
            if not ready.get("ok"):
                raise RuntimeError(str(ready.get("error") or "candidate reported load failure"))
            if ready.get("n_features") is not None and int(ready["n_features"]) != candidate_features:
                raise RuntimeError(
                    f"candidate worker reports {ready['n_features']} features, "
                    f"expected {candidate_features}"
                )
            smoke_features = (
                list(test_features)
                if test_features is not None
                else [0.0] * candidate_features
            )
            client = self._client_getter()
            if client is None:  # pragma: no cover - startup invariant
                raise RuntimeError("HTTP client is not available")
            resp = await client.post(
                handle.inference_url(),
                json={"features": smoke_features},
                timeout=httpx.Timeout(10.0),
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"smoke test returned HTTP {resp.status_code}: {resp.text[:200]}"
                )
            body = resp.json()
            if body.get("version") != version:
                raise RuntimeError("candidate reported a mismatched version")
            if body.get("label") not in candidate_label_set:
                raise RuntimeError("candidate returned a label outside its label set")
        except Exception as exc:
            # The slot is only freed once the process has actually exited.
            await self._abort_start(handle, slot_id, evaluation_id)
            with contextlib.suppress(FileNotFoundError):
                artifact_path.unlink()
            raise ShadowRequestError(f"candidate shadow load failed: {exc}") from exc

        ev = ShadowEvaluation(
            evaluation_id=evaluation_id,
            candidate_version=version,
            baseline_version=baseline["active_version"],
            sample_limit=sample_limit,
            slot_id=slot_id,
            handle=handle,
            artifact_path=str(artifact_path),
        )
        ev.manager = self
        ev.log(
            "candidate_ready",
            slot_id=slot_id,
            pid=handle.pid,
            n_features=candidate_features,
            n_classes=len(labels_list),
        )
        self._evaluations[evaluation_id] = ev
        self._prune()
        return ev

    def _release_without_process(self, evaluation_id: str, slot_id: str) -> None:
        with contextlib.suppress(Exception):
            self.registry.release_shadow_slot(slot_id, evaluation_id, process_exited=True)

    async def _abort_start(self, handle: WorkerHandle, slot_id: str, evaluation_id: str) -> None:
        await asyncio.to_thread(handle.stop, 5.0)
        exited = await asyncio.to_thread(handle.wait_exit, 5.0)
        if exited:
            self.registry.release_shadow_slot(slot_id, evaluation_id, process_exited=True)
        else:  # pragma: no cover - SIGKILL failure is exceptional
            logger = _logger()
            logger.error(
                "shadow candidate %s did not exit; slot %s stays occupied",
                evaluation_id,
                slot_id,
            )

    def _prune(self) -> None:
        done = [
            e for e in self._evaluations.values()
            if e.state in (STATE_COMPLETED, STATE_FAILED)
        ]
        if len(done) <= self._retention:
            return
        done.sort(key=lambda e: e.finished_at or e.created_at)
        for ev in done[: len(done) - self._retention]:
            self._evaluations.pop(ev.id, None)

    # -- queries / stop --------------------------------------------------
    def get(self, evaluation_id: str) -> Optional[ShadowEvaluation]:
        return self._evaluations.get(evaluation_id)

    def list(self) -> List[ShadowEvaluation]:
        return sorted(self._evaluations.values(), key=lambda e: e.created_at)

    def has_active(self) -> bool:
        return any(
            ev.state in (STATE_RUNNING, STATE_SETTLING)
            for ev in self._evaluations.values()
        )

    def request_stop(
        self, evaluation_id: str, reason: str = REASON_STOPPED, detail: Optional[str] = None
    ) -> Optional[ShadowEvaluation]:
        ev = self._evaluations.get(evaluation_id)
        if ev is None:
            return None
        if ev.request_stop(reason, detail):
            self._ensure_finalizer(ev)
        return ev

    async def active_version_changed(self, new_active: Optional[str]) -> None:
        for ev in list(self._evaluations.values()):
            if ev.state not in (STATE_RUNNING, STATE_SETTLING):
                continue
            if ev.baseline_version != new_active:
                self.request_stop(
                    ev.id,
                    REASON_ACTIVE_CHANGED,
                    f"active version changed from {ev.baseline_version!r} to {new_active!r}",
                )

    async def preempt_for_swap(self, timeout: float) -> bool:
        """Stop the evaluation that owns the borrowed slot so a swap can load.

        A shadow evaluation must never block a model replacement.  The upload
        calls this when no slot is free: sampling stops, already-sampled
        requests settle, the shadow process is stopped, and only then is its
        slot returned.  Returns True once the slot is free again.
        """
        owners = [
            ev for ev in self._evaluations.values()
            if ev.state in (STATE_RUNNING, STATE_SETTLING)
        ]
        if not owners:
            return False
        for ev in owners:
            self.request_stop(
                ev.id,
                REASON_PREEMPTED,
                "a model upload needs this process slot; sampling stopped and "
                "sampled requests were settled before the slot was released",
            )
        deadline = time.monotonic() + timeout
        for ev in owners:
            finalizer = ev.finalizer
            if finalizer is None:
                continue
            remaining = max(0.0, deadline - time.monotonic())
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(finalizer), timeout=remaining)
        # If a sampled request is still running (e.g. a slow official call), the
        # swap must not wait for it.  Settle what is left as uncomparable with a
        # stated reason and cancel the probes, so the process can exit and the
        # slot can be released.
        for ev in owners:
            if self.registry.shadow_slot_info(ev.id) is not None:
                self._force_settle(ev, REASON_PREEMPTED)
                finalizer = ev.finalizer
                if finalizer is not None:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.shield(finalizer), timeout=10.0)
        return any(
            self.registry.shadow_slot_info(ev.id) is None
            for ev in owners
        )

    def _force_settle(self, ev: ShadowEvaluation, reason: str) -> None:
        """Settle still-running samples now and cancel their probes."""
        if ev.pending <= 0:
            return
        ev.log("force_settle", pending=ev.pending, reason=reason)
        ev.force_settle_pending(reason)
        for task in [t for t in ev._probe_tasks if not t.done()]:
            task.cancel()

    # -- admission / probes ---------------------------------------------
    def admit(self, version: str, features: List[float], inference_id: str) -> Optional[ShadowSample]:
        """Mirror a newly admitted official request on every running evaluation.

        ``try_admit`` starts the stop/settle/finalize sequence itself when the
        limit is reached, so no extra bookkeeping is needed here.
        """
        sample = None
        for ev in self._evaluations.values():
            if ev.state != STATE_RUNNING:
                continue
            candidate = ev.try_admit(version, features, inference_id)
            if candidate is not None:
                sample = candidate
                self._start_probe(ev, candidate)
        return sample

    def _start_probe(self, ev: ShadowEvaluation, sample: ShadowSample) -> None:
        if not self.registry.shadow_probe_started(ev.slot_id, ev.id):
            sample.candidate_done(None, None, None, error="shadow slot is no longer owned")
            return
        task = asyncio.create_task(self._probe(ev, sample))
        ev._probe_tasks.add(task)
        self._tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            ev._probe_tasks.discard(t)
            self._tasks.discard(t)
            self.registry.shadow_probe_completed(ev.slot_id, ev.id)

        task.add_done_callback(_done)

    async def _probe(self, ev: ShadowEvaluation, sample: ShadowSample) -> None:
        try:
            async with self._probe_sem:
                client = self._client_getter()
                if client is None:  # pragma: no cover - shutdown race
                    raise RuntimeError("HTTP client is closed")
                resp = await client.post(
                    ev.handle.inference_url(),
                    json={"features": list(sample.record.features)},
                    timeout=httpx.Timeout(self.probe_timeout_seconds),
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"candidate returned HTTP {resp.status_code}: {resp.text[:200]}")
                body = resp.json()
                if body.get("version") != ev.candidate_version:
                    raise RuntimeError("candidate reported a mismatched version")
                sample.candidate_done(
                    body.get("label"),
                    _as_float(body.get("score")),
                    _as_float(body.get("elapsed_ms")),
                )
        except asyncio.CancelledError:
            sample.candidate_done(None, None, None, error="probe_cancelled")
            raise
        except Exception as exc:  # candidate failure never reaches the official request
            sample.candidate_done(
                None, None, None, error=f"{type(exc).__name__}: {str(exc)[:280]}"
            )

    # -- finalization ----------------------------------------------------
    def _ensure_finalizer(self, ev: ShadowEvaluation) -> None:
        if ev.finalizer is None or ev.finalizer.done():
            ev.finalizer = asyncio.create_task(self._finalize(ev))
            self._tasks.add(ev.finalizer)
            ev.finalizer.add_done_callback(self._tasks.discard)

    async def _finalize(self, ev: ShadowEvaluation) -> None:
        try:
            wait_seconds = self.settle_timeout_seconds if ev.pending > 0 else 0.0
            settled = True
            if ev.pending > 0:
                settled = await _wait_event(ev._settled_event, wait_seconds)
            if not settled:
                ev.log("settle_timeout", pending=ev.pending)
                ev.force_settle_pending(UNCOMPARABLE_SETTLE_TIMEOUT)
                # Cancel probes that are still queued/running; their slot
                # accounting is settled by the task done-callbacks.
                tasks = [t for t in ev._probe_tasks if not t.done()]
                for task in tasks:
                    task.cancel()
                if tasks:
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(
                            asyncio.gather(*tasks, return_exceptions=True), timeout=5.0
                        )
            # Only now, with no sampled probe still running, stop the process.
            await asyncio.to_thread(ev.handle.stop, 10.0)
            exited = await asyncio.to_thread(ev.handle.wait_exit, 10.0)
            ev.process_exited = exited
            if not exited:
                ev.state = STATE_FAILED
                ev.termination_detail = (
                    f"{ev.termination_detail or ''}"
                    + "; shadow process did not exit; slot is retained until it does"
                ).strip("; ")
                ev.log("slot_retained", reason="shadow process still alive")
                return
            ev.log("shadow_process_exited", pid=ev.handle.pid)
            await self._try_release(ev)
            ev.state = STATE_COMPLETED
            ev.finished_at = time.time()
            ev.log(
                "evaluation_completed",
                agreed=ev.agreed,
                disagreed=ev.disagreed,
                uncomparable=ev.uncomparable,
            )
            with contextlib.suppress(FileNotFoundError):
                Path(ev.artifact_path).unlink()
            self._prune()
        except asyncio.CancelledError:
            raise
        except Exception:
            _logger().exception("shadow evaluation %s failed during finalization", ev.id)
            ev.state = STATE_FAILED
            ev.finished_at = time.time()
            ev.log("finalization_error")

    async def _try_release(self, ev: ShadowEvaluation) -> None:
        """Release the slot only after the OS process is gone and probes settled."""
        deadline = time.monotonic() + 5.0
        while True:
            info = self.registry.shadow_slot_info(ev.id)
            if info is None:
                ev.slot_released = True
                return
            if info["in_flight"] == 0:
                released = self.registry.release_shadow_slot(
                    ev.slot_id, ev.id, process_exited=ev.process_exited
                )
                ev.slot_released = released
                if released:
                    ev.log("slot_released", slot_id=ev.slot_id)
                else:
                    ev.log("slot_release_refused", slot_id=ev.slot_id)
                return
            if time.monotonic() >= deadline:
                ev.log("slot_release_deferred", pending=info["in_flight"])
                ev.slot_released = False
                return
            await asyncio.sleep(0.02)

    # -- monitor ---------------------------------------------------------
    async def _monitor_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(0.1)
                if self._closing:
                    return
                await self._monitor_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                _logger().exception("shadow monitor error")

    async def _monitor_once(self) -> None:
        active = self.registry.active_version()
        for ev in list(self._evaluations.values()):
            if ev.state in (STATE_RUNNING, STATE_SETTLING):
                if ev.handle is not None and not ev.handle.alive():
                    self.request_stop(
                        ev.id,
                        REASON_SHADOW_EXITED,
                        f"shadow worker for {ev.candidate_version!r} exited unexpectedly",
                    )
                elif ev.baseline_version != active:
                    self.request_stop(
                        ev.id,
                        REASON_ACTIVE_CHANGED,
                        f"active version changed from {ev.baseline_version!r} to {active!r}",
                    )
            elif ev.state == STATE_FAILED and not ev.slot_released:
                # A failed finalization left the slot occupied.  Reclaim it as
                # soon as the OS process is actually gone.
                if ev.handle is not None and not ev.handle.alive():
                    exited = await asyncio.to_thread(ev.handle.wait_exit, 1.0)
                    if exited:
                        ev.process_exited = True
                        await self._try_release(ev)
                        if ev.slot_released:
                            ev.state = STATE_COMPLETED
                            ev.finished_at = time.time()
                            ev.log("evaluation_completed_after_release")


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


async def _wait_event(event: asyncio.Event, timeout: float) -> bool:
    try:
        await asyncio.wait_for(event.wait(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        return False


def _logger() -> Any:
    import logging

    return logging.getLogger("qc.shadow")
