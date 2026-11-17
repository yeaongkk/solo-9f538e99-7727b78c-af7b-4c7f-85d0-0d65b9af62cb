"""Edge QC classifier inference service with two-process hot model swapping.

Public surface (see ``/docs``):

* ``POST /infer``            -- classify a feature vector with a client timeout
* ``POST /admin/models``     -- upload a classifier artifact and hot-swap it in
* ``GET  /admin/versions``   -- version registry
* ``GET  /admin/status``     -- active version, in-flight counts, process states
* ``GET  /healthz``          -- liveness

The invariants live in ``app/process_manager.py``.  In short: every model
version runs in its own OS process, at most two such processes exist at once,
requests are pinned to the version active at admission, and a retired version
only releases its slot once every inference it actually accepted has finished
inside its worker -- regardless of whether the client is still waiting.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.models import ModelValidationError, load_model, save_artifact, validate_artifact
from app.process_manager import (
    STATE_DRAINING,
    STATE_IDLE,
    VERSION_ACTIVE,
    VERSION_FAILED,
    VERSION_LOADING,
    VERSION_RETIRED,
    FeatureMismatch,
    NoActiveModel,
    NoCapacity,
    Registry,
    ShadowConflict,
    SwapConflict,
    WorkerHandle,
)
from app.shadow import ShadowManager, ShadowRequestError

logger = logging.getLogger("qc.service")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
MODEL_DIR = DATA_DIR / "models"
STAGING_DIR = DATA_DIR / "staging"
WORK_DIR = DATA_DIR / "workers"
DEFAULT_TIMEOUT_MS = int(os.environ.get("DEFAULT_INFER_TIMEOUT_MS", "5000"))
MAX_TIMEOUT_MS = 600_000
# How long an upload may wait for a draining slot to be released before 429.
SWAP_WAIT_SECONDS = float(os.environ.get("SWAP_WAIT_SECONDS", "3"))
# How long shutdown waits for accepted inference to finish before killing workers.
SHUTDOWN_GRACE_SECONDS = float(os.environ.get("SHUTDOWN_GRACE_SECONDS", "20"))
# Shadow evaluation tuning.
SHADOW_PROBE_TIMEOUT_SECONDS = float(os.environ.get("SHADOW_PROBE_TIMEOUT_SECONDS", "30"))
SHADOW_SETTLE_TIMEOUT_SECONDS = float(os.environ.get("SHADOW_SETTLE_TIMEOUT_SECONDS", "60"))
SHADOW_MAX_CONCURRENCY = int(os.environ.get("SHADOW_MAX_CONCURRENCY", "32"))
MAX_SHADOW_SAMPLE_LIMIT = 1_000_000


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class InferRequest(BaseModel):
    features: List[float] = Field(..., description="Feature vector for the classifier")
    timeout_ms: Optional[int] = Field(
        None,
        ge=1,
        le=MAX_TIMEOUT_MS,
        description=(
            "How long the client is willing to wait, in milliseconds. On expiry the "
            "API returns 504; the model process keeps computing to completion."
        ),
    )
    timeout_seconds: Optional[float] = Field(
        None,
        gt=0,
        le=MAX_TIMEOUT_MS / 1000.0,
        description=(
            "Same as timeout_ms, expressed in seconds (e.g. 0.2). If both are "
            "provided, timeout_ms wins."
        ),
    )
    slow_ms: int = Field(
        0,
        ge=0,
        le=600_000,
        description=(
            "Demo hook: ask the model process to spend this long on the computation "
            "before scoring. Use with a small timeout_ms to demonstrate the 504 / "
            "drain behaviour."
        ),
    )

    @field_validator("features")
    @classmethod
    def _features_present(cls, value: List[float]) -> List[float]:
        if not value:
            raise ValueError("features must contain at least one value")
        return value


class InferResponse(BaseModel):
    version: str
    label: str
    score: float
    inference_id: str
    elapsed_ms: float


class TimeoutResponse(BaseModel):
    detail: Dict[str, Any]


class ModelUpload(BaseModel):
    version: str = Field(..., description="Unique version id, e.g. 'v3'")
    weights: List[List[float]] = Field(..., description="(n_classes x n_features) matrix")
    bias: List[float] = Field(..., description="Bias vector of length n_classes")
    labels: List[str] = Field(..., description="Class label for each weight row")
    test_features: Optional[List[float]] = Field(
        None,
        description="Vector used for the pre-activation smoke test; defaults to all zeros",
    )
    expected_active_version: Optional[str] = Field(
        None,
        description=(
            "Optimistic-concurrency guard: swap only if this is still the active "
            "version. Of concurrent swaps away from the same old version at most "
            "one succeeds."
        ),
    )
    slow_load_ms: int = Field(
        0,
        ge=0,
        le=60_000,
        description="Demo hook: delay worker readiness to observe the old version serving.",
    )
    simulate_load_failure: bool = Field(
        False,
        description="Demo hook: make the worker report a load failure after starting.",
    )


class SlotView(BaseModel):
    slot_id: str
    version: Optional[str]
    role: str = "model"
    shadow_id: Optional[str] = None
    process_state: str
    pid: Optional[int]
    in_flight: int
    accepted: int
    completed: int
    alive: Optional[bool]


class StatusView(BaseModel):
    active_version: Optional[str]
    version: Optional[str]
    total_in_flight: int
    total_accepted: int
    total_completed: int
    slots_in_use: int
    capacity: int
    slots: List[SlotView]
    versions: List[Dict[str, Any]]


class SwapResult(BaseModel):
    version: str
    previous_version: Optional[str]
    slot_id: str
    state: str
    process_state: str
    pid: Optional[int]
    activated_at: float
    test_label: str
    load_seconds: float


class ShadowCreateRequest(BaseModel):
    version: str = Field(
        ...,
        description=(
            "Candidate id. It is kept separate from the model-version registry, "
            "so a shadow candidate can never be promoted or served."
        ),
    )
    weights: List[List[float]] = Field(..., description="(n_classes x n_features) matrix")
    bias: List[float] = Field(..., description="Bias vector of length n_classes")
    labels: List[str] = Field(
        ...,
        description=(
            "Label set; must be exactly equal (not just the same size) to the "
            "active version's label set."
        ),
    )
    sample_limit: int = Field(
        ...,
        ge=1,
        le=MAX_SHADOW_SAMPLE_LIMIT,
        description=(
            "Maximum number of newly admitted /infer requests to mirror. "
            "Sampling stops when the limit is reached."
        ),
    )
    test_features: Optional[List[float]] = Field(
        None,
        description=(
            "Vector for the candidate's smoke test; defaults to zeros. Must match "
            "the active version's feature width."
        ),
    )
    expected_active_version: Optional[str] = Field(
        None,
        description=(
            "Optional optimistic guard: refuse if this is not the active version "
            "at creation time."
        ),
    )
    slow_load_ms: int = Field(
        0,
        ge=0,
        le=60_000,
        description="Demo hook: delay candidate readiness (the official path is unaffected).",
    )


class ShadowSampleView(BaseModel):
    seq: int
    inference_id: str
    outcome: str
    comparison_reason: Optional[str]
    official_label: Optional[str]
    official_score: Optional[float]
    official_elapsed_ms: Optional[float]
    official_error: Optional[str]
    candidate_label: Optional[str]
    candidate_score: Optional[float]
    candidate_elapsed_ms: Optional[float]
    candidate_error: Optional[str]
    admitted_at: float


class ShadowView(BaseModel):
    id: str
    state: str
    candidate_version: str
    baseline_version: str
    sample_limit: int
    admitted: int
    settled: int
    pending: int
    agreed: int
    disagreed: int
    uncomparable: int
    official_ok: int
    official_errors: int
    candidate_ok: int
    candidate_errors: int
    agreement_rate: Optional[float]
    uncomparable_reasons: Dict[str, int]
    termination_reason: Optional[str]
    termination_detail: Optional[str]
    slot_id: str
    pid: Optional[int]
    process_exited: bool
    slot_released: bool
    samples: List[ShadowSampleView]
    samples_truncated: bool
    events: List[Dict[str, Any]]
    created_at: float
    started_at: float
    finished_at: Optional[float]


class ShadowSummary(BaseModel):
    id: str
    state: str
    candidate_version: str
    baseline_version: str
    sample_limit: int
    admitted: int
    settled: int
    pending: int
    agreed: int
    disagreed: int
    uncomparable: int
    agreement_rate: Optional[float]
    termination_reason: Optional[str]
    slot_id: str
    pid: Optional[int]
    process_exited: bool
    slot_released: bool
    created_at: float
    finished_at: Optional[float]


class ShadowListResponse(BaseModel):
    active_version: Optional[str]
    evaluations: List[ShadowSummary]


class ShadowStopResponse(BaseModel):
    id: str
    state: str
    accepted: bool
    termination_reason: Optional[str]
    termination_detail: Optional[str]
    pending: int


# ---------------------------------------------------------------------------
# Inference service
# ---------------------------------------------------------------------------


class InferenceService:
    def __init__(self) -> None:
        self.manager: Any = None
        self.registry: Registry
        self.handles: Dict[str, WorkerHandle] = {}
        self.client: Optional[httpx.AsyncClient] = None
        self._drain_task: Optional[asyncio.Task] = None
        self._closing = False
        self._draining: set[str] = set()
        self._background: set[asyncio.Task] = set()
        self._swap_lock = asyncio.Lock()  # serialises swaps inside this process
        self._lock_file: Any = None
        self.shadow: Optional[ShadowManager] = None

    # -- lifecycle -------------------------------------------------------
    async def startup(self) -> None:
        for path in (DATA_DIR, MODEL_DIR, STAGING_DIR, WORK_DIR):
            path.mkdir(parents=True, exist_ok=True)
        self._lock_file = open(DATA_DIR / "api.lock", "a+")
        try:
            import fcntl

            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # pragma: no cover - non-POSIX
            pass
        except OSError as exc:
            raise RuntimeError(
                "another API process already owns this data directory; the "
                "service must run as a single process so the two-slot budget "
                "has a single owner"
            ) from exc
        self.manager = _new_manager()
        self.registry = Registry(self.manager)
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=None, write=None, pool=None),
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=128),
        )
        self.shadow = ShadowManager(
            registry=self.registry,
            client_getter=lambda: self.client,
            staging_dir=STAGING_DIR,
            work_dir=WORK_DIR,
            probe_timeout_seconds=SHADOW_PROBE_TIMEOUT_SECONDS,
            settle_timeout_seconds=SHADOW_SETTLE_TIMEOUT_SECONDS,
            max_probe_concurrency=SHADOW_MAX_CONCURRENCY,
        )
        self.shadow.start()
        self._drain_task = asyncio.create_task(self._drain_loop())
        bootstrap_version = os.environ.get("BOOTSTRAP_VERSION")
        bootstrap_model = os.environ.get("BOOTSTRAP_MODEL")
        if bootstrap_version and bootstrap_model and Path(bootstrap_model).is_file():
            try:
                await self.swap_in_path(
                    version=bootstrap_version,
                    source_path=bootstrap_model,
                    expected_active=None,
                    test_features=None,
                    slow_load_ms=0,
                    simulate_load_failure=False,
                )
                logger.info("bootstrapped model %s", bootstrap_version)
            except Exception:
                logger.exception(
                    "bootstrap model %s failed; service starts without a model",
                    bootstrap_version,
                )

    async def shutdown(self) -> None:
        self._closing = True
        if self._drain_task is not None:
            self._drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._drain_task
            self._drain_task = None
        # Shadow evaluations first: stop sampling, settle sampled requests,
        # then stop the shadow processes and release their slots.  Bounded.
        if self.shadow is not None:
            with contextlib.suppress(Exception):
                await self.shadow.shutdown()
        # Let accepted inference settle so no in-flight work is killed halfway
        # and no worker is left orphaned.  Bounded so shutdown cannot hang.
        if self._background:
            logger.info("waiting for %d in-flight inference call(s)", len(self._background))
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*self._background, return_exceptions=True),
                    timeout=SHUTDOWN_GRACE_SECONDS,
                )
        for task in list(self._background):
            task.cancel()
        for handle in list(self.handles.values()):
            await asyncio.to_thread(handle.stop, 5.0)
        self.handles.clear()
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        if self.manager is not None:
            with contextlib.suppress(Exception):
                self.manager.shutdown()
            self.manager = None
        self.shadow = None
        if self._lock_file is not None:
            with contextlib.suppress(Exception):
                self._lock_file.close()
            self._lock_file = None

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _artifact_path(version: str) -> Path:
        return MODEL_DIR / f"{version}.json"

    def _persist_artifact(self, version: str, source_path: str) -> None:
        """Copy the promoted artifact into the durable per-version location."""
        target = self._artifact_path(version)
        tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
        with open(source_path, "rb") as src, open(tmp, "wb") as dst:
            dst.write(src.read())
        os.replace(tmp, target)

    async def _reserve_slot(self, version: str) -> str:
        """Reserve a process slot for a candidate, waiting briefly for a drain.

        A slot that is draining with zero in-flight work is about to be freed
        by the drain loop; waiting a couple of seconds avoids spurious 429s
        without ever exceeding two processes.  If the drain is held up by real
        in-flight work the wait expires and the caller gets 429.  A shadow
        evaluation borrowing the free slot never blocks a swap: it is stopped
        (settling its samples and exiting its process) before the retry.
        """
        deadline = time.monotonic() + SWAP_WAIT_SECONDS
        preempted = False
        while True:
            try:
                return self.registry.reserve_any_slot(version)
            except SwapConflict as exc:
                # e.g. the version id was registered concurrently, or a retry
                # of a failed id raced a live one.
                raise HTTPException(
                    status_code=409,
                    detail={"error": "version_exists", "message": str(exc)},
                ) from exc
            except NoCapacity as exc:
                if (
                    not preempted
                    and self.shadow is not None
                    and self.shadow.has_active()
                ):
                    preempted = True
                    remaining = max(0.5, deadline - time.monotonic())
                    freed = await self.shadow.preempt_for_swap(timeout=remaining)
                    logger.info(
                        "preempted shadow evaluation for upload %s (slot freed=%s)",
                        version,
                        freed,
                    )
                    continue
                if time.monotonic() >= deadline:
                    raise HTTPException(
                        status_code=429,
                        detail={
                            "error": "capacity_exhausted",
                            "message": str(exc),
                            "active_version": self.registry.active_version(),
                        },
                        headers={"Retry-After": "1"},
                    ) from exc
                await asyncio.sleep(0.05)

    async def _salvage_candidate(
        self, version: str, handle: WorkerHandle, reason: str
    ) -> None:
        """Stop a failed candidate, wait for exit, then free its slot."""
        self.handles.pop(version, None)
        await asyncio.to_thread(handle.stop, 5.0)
        self.registry.fail_candidate(version, reason)
        logger.warning("candidate %s failed: %s", version, reason)

    async def _test_candidate(
        self, version: str, test_features: Optional[List[float]]
    ) -> Dict[str, Any]:
        handle = self.handles[version]
        # Test against the exact artifact file this candidate process loaded,
        # not a shared per-version path (concurrent uploads use staged files).
        artifact = load_model(handle.model_path, version=version)
        features = (
            list(test_features)
            if test_features is not None
            else [0.0] * artifact.n_features
        )
        if len(features) != artifact.n_features:
            raise RuntimeError(
                f"test_features must have {artifact.n_features} values, got {len(features)}"
            )
        assert self.client is not None
        resp = await self.client.post(
            handle.inference_url(),
            json={"features": features},
            timeout=httpx.Timeout(10.0),
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"candidate smoke test failed with HTTP {resp.status_code}: {resp.text[:300]}"
            )
        body = resp.json()
        if body.get("version") != version:
            raise RuntimeError("candidate reported a mismatched version")
        if body.get("label") not in artifact.labels:
            raise RuntimeError("candidate returned a label outside the label set")
        return body

    # -- swap ------------------------------------------------------------
    async def swap_in_path(
        self,
        version: str,
        source_path: str,
        expected_active: Optional[str],
        test_features: Optional[List[float]],
        slow_load_ms: int,
        simulate_load_failure: bool,
    ) -> SwapResult:
        """Load a candidate in a fresh process, smoke-test it, then promote it.

        The old version keeps serving until the promotion is a single atomic
        registry operation.  On any failure the candidate is stopped, its slot
        freed, and the old version is left untouched.
        """
        # Snapshot the active version *before* waiting on the in-process swap
        # lock.  ``expected_active`` replaces the snapshot when the caller
        # supplies one.  Competing swaps therefore carry the same old version,
        # and the registry claim (keyed by that version) lets exactly one win.
        observed = (
            expected_active
            if expected_active is not None
            else self.registry.active_version()
        )
        # Fail fast on a known-live version id before taking the swap claim, so
        # the common duplicate-upload case never disturbs the claim table.
        existing = self.registry.version_info(version)
        if existing is not None and existing["state"] != VERSION_FAILED:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "version_exists",
                    "message": f"version {version!r} already exists ({existing['state']})",
                },
            )
        token = uuid.uuid4().hex
        # Claim outside the in-process lock so that a second swap observing the
        # same old version fails immediately instead of queueing behind the
        # first (which may be slow to load) and then failing anyway.
        try:
            old_version = self.registry.begin_swap(observed, token)
        except SwapConflict as exc:
            raise HTTPException(
                status_code=409,
                detail={"error": "swap_conflict", "message": str(exc)},
            ) from exc

        async with self._swap_lock:
            slot_id: Optional[str] = None
            handle: Optional[WorkerHandle] = None
            committed = False
            try:
                # Re-check under the lock: a concurrent request may have
                # registered this version while we waited.
                slot_id = await self._reserve_slot(version)

                handle = WorkerHandle(
                    slot_id=slot_id,
                    version=version,
                    model_path=source_path,
                    work_dir=str(WORK_DIR),
                )
                self.handles[version] = handle
                handle.spawn(
                    slow_load_ms=slow_load_ms,
                    simulate_load_failure=simulate_load_failure,
                )
                self.registry.set_pid(version, handle.pid or -1)

                load_timeout = 30.0 + max(0, slow_load_ms) / 1000.0
                try:
                    ready = await asyncio.to_thread(handle.wait_ready, load_timeout)
                except Exception as exc:
                    await self._salvage_candidate(version, handle, str(exc))
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "candidate_load_failed",
                            "message": str(exc),
                            "fallback_version": self.registry.active_version(),
                        },
                    ) from exc
                if not ready.get("ok"):
                    reason = str(ready.get("error") or "worker reported load failure")
                    await self._salvage_candidate(version, handle, reason)
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "candidate_load_failed",
                            "message": reason,
                            "fallback_version": self.registry.active_version(),
                        },
                    )
                if ready.get("n_features") is not None:
                    self.registry.set_model_shape(
                        version,
                        int(ready["n_features"]),
                        int(ready.get("n_classes", 0)),
                        labels=ready.get("labels"),
                    )

                try:
                    test_body = await self._test_candidate(version, test_features)
                except Exception as exc:
                    await self._salvage_candidate(
                        version, handle, f"smoke test failed: {exc}"
                    )
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "candidate_test_failed",
                            "message": str(exc),
                            "fallback_version": self.registry.active_version(),
                        },
                    ) from exc

                self.registry.mark_candidate_tested(version)
                try:
                    self.registry.commit_swap(version, old_version, token)
                except SwapConflict as exc:
                    await self._salvage_candidate(version, handle, str(exc))
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "error": "swap_conflict",
                            "message": str(exc),
                            "active_version": self.registry.active_version(),
                        },
                    ) from exc
                committed = True
                # Keep a durable copy of what is now serving.  Staged uploads
                # are cleaned up by the endpoint; this snapshot is what a
                # future restart can reload.
                try:
                    self._persist_artifact(version, source_path)
                except Exception:
                    logger.exception("failed to persist artifact for %s", version)

                new_info = self.registry.version_info(version)
                assert new_info is not None
                logger.info(
                    "activated model %s in %s (previous=%s, pid=%s)",
                    version,
                    slot_id,
                    old_version,
                    handle.pid,
                )
                # A shadow evaluation is tied to the baseline it was created
                # against.  A change of active version ends it (its samples are
                # settled, then its process is stopped and its slot released).
                if self.shadow is not None:
                    await self.shadow.active_version_changed(version)
                return SwapResult(
                    version=version,
                    previous_version=old_version,
                    slot_id=slot_id,
                    state=new_info["state"],
                    process_state=new_info["process_state"],
                    pid=handle.pid,
                    activated_at=float(new_info["activated_at"]),
                    test_label=test_body["label"],
                    load_seconds=float(ready.get("load_seconds", 0.0)),
                )
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception("swap of %s failed", version)
                raise HTTPException(
                    status_code=500,
                    detail={"error": "swap_failed", "message": str(exc)},
                ) from exc
            finally:
                if not committed:
                    if handle is not None and version in self.handles:
                        await self._salvage_candidate(version, handle, "swap aborted")
                    elif slot_id is not None:
                        self.registry.fail_candidate(version, "swap aborted")
                self.registry.end_swap(old_version, token)

    # -- draining --------------------------------------------------------
    async def _drain_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(0.05)
                await self.drain_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("drain loop error")

    async def drain_once(self) -> None:
        snapshot = self.registry.snapshot()
        for version, info in snapshot["versions"].items():
            handle = self.handles.get(version)
            # Unexpected worker death: a crashed worker cannot be part of the
            # two-process budget any more, but its slot must still be reclaimed
            # so the machine does not appear full forever.
            if handle is not None and not handle.alive():
                self._reap_dead_worker(version, info)

            if info["state"] not in (VERSION_RETIRED, VERSION_FAILED):
                continue
            if info["process_state"] not in (STATE_DRAINING, STATE_IDLE):
                continue
            slot = next(
                (s for s in snapshot["slots"] if s["slot_id"] == info["slot_id"]),
                None,
            )
            if slot is None or slot["version"] != version:
                continue
            if version in self._draining:
                continue
            # The drain gate: only stop the process once no accepted request
            # is still running inside it.
            if self.registry.version_in_flight(version) > 0:
                continue
            self._draining.add(version)
            try:
                if handle is not None:
                    await asyncio.to_thread(handle.stop, 10.0)
                    await asyncio.to_thread(handle.wait_exit, 10.0)
                released = self.registry.release_slot(
                    slot["slot_id"], version, process_exited=True
                )
                if released:
                    self.handles.pop(version, None)
                    logger.info("drained %s; slot %s released", version, slot["slot_id"])
            except Exception:
                logger.exception("failed to drain %s", version)
            finally:
                self._draining.discard(version)

    def _reap_dead_worker(self, version: str, info: Dict[str, Any]) -> None:
        """Reclaim bookkeeping for a worker process that died unexpectedly."""
        self.handles.pop(version, None)
        if info["state"] in (VERSION_ACTIVE, VERSION_LOADING):
            self.registry.settle_dead_worker(version)
            if self.registry.fail_active(version, "worker process exited unexpectedly"):
                logger.error("active model %s died; service has no active model", version)
        elif info["state"] in (VERSION_RETIRED, VERSION_FAILED):
            self.registry.settle_dead_worker(version)
            with contextlib.suppress(Exception):
                self.registry.release_slot(info["slot_id"], version, process_exited=True)

    # -- inference -------------------------------------------------------
    async def infer(
        self, features: List[float], timeout_ms: int, slow_ms: int = 0
    ) -> InferResponse:
        try:
            version, _slot_id = self.registry.accept_work(len(features))
        except FeatureMismatch as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "feature_dimension_mismatch",
                    "message": str(exc),
                    "version": exc.version,
                    "expected_features": exc.expected,
                    "received_features": len(features),
                },
            ) from exc
        except NoActiveModel as exc:
            raise HTTPException(
                status_code=503,
                detail={"error": "no_active_model", "message": str(exc)},
            ) from exc

        handle = self.handles.get(version)
        if handle is None:  # pragma: no cover - registry/handle invariant
            self.registry.complete_work(version)
            raise HTTPException(
                status_code=503,
                detail={"error": "worker_missing", "message": f"worker for {version} is gone"},
            )

        payload: Dict[str, Any] = {"features": features}
        if slow_ms:
            payload["slow_ms"] = slow_ms
        inference_id = uuid.uuid4().hex

        # Mirror the request on any running shadow evaluation.  This happens
        # synchronously at admission (so the sample limit cannot be exceeded),
        # starts a separate task, and cannot delay or alter the official call.
        # Even an unexpected bookkeeping bug must not fail official inference.
        shadow_sample = None
        if self.shadow is not None:
            try:
                shadow_sample = self.shadow.admit(version, features, inference_id)
            except Exception:
                logger.exception("shadow admission failed; official request continues")

        # Shield the worker call from this request's timeout/cancellation.  The
        # in-flight counter must only clear when the model process is actually
        # done; a 504 or disconnected client must not fake completion.
        task = asyncio.create_task(self._proxy_inference(version, handle, payload))
        self._background.add(task)

        def _official_done(done: asyncio.Task) -> None:
            self._background.discard(done)
            if shadow_sample is None:
                return
            # Record the *actual* official result even if the client already
            # got a 504 and stopped waiting: the comparison uses real results.
            try:
                result = done.result()
            except asyncio.CancelledError:
                shadow_sample.official_done(None, None, None, error="official_cancelled")
            except Exception as exc:
                shadow_sample.official_done(
                    None, None, None, error=f"{type(exc).__name__}: {str(exc)[:280]}"
                )
            else:
                shadow_sample.official_done(
                    result.get("label"),
                    _float_or_none(result.get("score")),
                    _float_or_none(result.get("elapsed_ms")),
                )

        task.add_done_callback(_official_done)

        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout_ms / 1000.0)
        except asyncio.TimeoutError:
            elapsed = (time.perf_counter() - started) * 1000.0
            logger.warning(
                "inference on %s exceeded %dms (request %s); worker continues",
                version,
                timeout_ms,
                inference_id,
            )
            raise HTTPException(
                status_code=504,
                detail={
                    "error": "inference_timeout",
                    "version": version,
                    "timeout_ms": timeout_ms,
                    "elapsed_ms": round(elapsed, 3),
                    "note": (
                        "The client stopped waiting, but the model process continues "
                        "the computation; its slot is not released until that work "
                        "actually finishes."
                    ),
                },
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "worker_unreachable",
                    "version": version,
                    "message": str(exc),
                },
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=502,
                detail={"error": "worker_error", "version": version, "message": str(exc)},
            ) from exc

        elapsed = (time.perf_counter() - started) * 1000.0
        return InferResponse(
            version=version,
            label=result["label"],
            score=float(result["score"]),
            inference_id=inference_id,
            elapsed_ms=round(elapsed, 3),
        )

    async def _proxy_inference(
        self, version: str, handle: WorkerHandle, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        try:
            assert self.client is not None
            resp = await self.client.post(handle.inference_url(), json=payload)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"worker {version} returned HTTP {resp.status_code}: {resp.text[:300]}"
                )
            return resp.json()
        finally:
            # Runs once, when the worker call actually settles.  This is the
            # only place a request leaves the drain gate.
            self.registry.complete_work(version)

    # -- status ----------------------------------------------------------
    def status(self) -> StatusView:
        snapshot = self.registry.snapshot()
        slots: List[SlotView] = []
        total_in_flight = 0
        total_accepted = 0
        total_completed = 0
        active = snapshot["active_version"]
        for slot in snapshot["slots"]:
            handle: Any = None
            if slot.get("role") == "shadow":
                if self.shadow is not None:
                    ev = self.shadow.get(slot.get("shadow_id") or "")
                    handle = ev.handle if ev is not None else None
            elif slot["version"]:
                handle = self.handles.get(slot["version"])
            alive = handle.alive() if handle is not None else None
            total_in_flight += int(slot["in_flight"])
            total_accepted += int(slot["accepted"])
            total_completed += int(slot["completed"])
            slots.append(
                SlotView(
                    slot_id=slot["slot_id"],
                    version=slot["version"],
                    role=slot.get("role", "model"),
                    shadow_id=slot.get("shadow_id"),
                    process_state=slot["process_state"],
                    pid=slot["pid"],
                    in_flight=int(slot["in_flight"]),
                    accepted=int(slot["accepted"]),
                    completed=int(slot["completed"]),
                    alive=alive,
                )
            )
        return StatusView(
            active_version=active,
            version=active,
            total_in_flight=total_in_flight,
            total_accepted=total_accepted,
            total_completed=total_completed,
            slots_in_use=snapshot["slots_in_use"],
            capacity=snapshot["capacity"],
            slots=slots,
            versions=sorted(
                snapshot["versions"].values(), key=lambda v: v.get("created_at", 0)
            ),
        )


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _new_manager() -> Any:
    """Create the registry manager, preferring ``fork`` on POSIX.

    The manager server is started once during startup, before the API handles
    requests; using ``fork`` avoids re-importing the uvicorn entry point in a
    spawned child.  On platforms without ``fork`` the default context is used.
    """
    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - Windows / spawn-only platforms
        ctx = multiprocessing.get_context()
    return ctx.Manager()


service = InferenceService()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    await service.startup()
    try:
        yield
    finally:
        await service.shutdown()


app = FastAPI(
    title="Edge QC Classifier Inference Service",
    version="1.1.0",
    description=(
        "Linear classifier inference with live model replacement on an edge QC "
        "machine that can host at most **two model processes**.\n\n"
        "* `POST /admin/models` uploads `weights`, `bias` and `labels`; the new "
        "version is loaded in a free process, smoke-tested, then promoted. The "
        "old version keeps serving during load and keeps serving if the new one "
        "fails.\n"
        "* `POST /infer` returns the top-scoring label and the version. Requests "
        "are pinned to the version active when accepted. `timeout_ms` (or "
        "`timeout_seconds`) bounds the *client wait only*: on expiry you get 504 "
        "while the worker keeps working and keeps its slot.\n"
        "* `POST /admin/shadow-evaluations` loads a candidate in a **free** slot "
        "and mirrors newly admitted `/infer` requests to it. Official responses "
        "never wait for, or use, the candidate. Results count agreements, "
        "disagreements and uncomparable samples from the two real worker "
        "results. Refused with 429 when no slot is free. Sampling stops at "
        "`sample_limit` or on stop; results are final after sampled requests "
        "settle. A change of active version or the shadow process exiting ends "
        "the evaluation with a stated reason. The slot is released only after "
        "the shadow process has exited.\n"
        "* `GET /admin/shadow-evaluations` lists evaluations; "
        "`GET /admin/shadow-evaluations/{id}` returns counts and per-request "
        "detail; `POST /admin/shadow-evaluations/{id}/stop` stops sampling.\n"
        "* `GET /admin/status` shows the active version, in-flight counts and each "
        "process slot's state (`loading` / `active` / `draining` / `shadow` / "
        "`idle`).\n\n"
        "**Demos**\n"
        "- Shadow evaluation: upload `v1`, create a shadow with a compatible "
        "candidate and `sample_limit: 3`, send three `/infer` calls, then read "
        "the evaluation result.\n"
        "- Slow inference: `POST /infer` with `slow_ms: 3000`, `timeout_ms: 200`, "
        "then watch `/admin/status` and try uploading another version: while the "
        "drained version still works, only one slot is free.\n"
        "- Load failure: upload with `simulate_load_failure: true` (or malformed "
        "weights). You get 502 and the old version remains active.\n"
        "- Capacity: trigger a slow in-flight request, swap once, then try a third "
        "upload -> 429 until the slow work finishes and the slot is released."
    ),
    lifespan=lifespan,
)


@app.get("/healthz", tags=["ops"], summary="Liveness probe")
def healthz() -> Dict[str, Any]:
    active = service.registry.active_version()
    return {"ok": True, "active_version": active}


@app.post(
    "/infer",
    response_model=InferResponse,
    responses={
        504: {
            "model": TimeoutResponse,
            "description": "Client timeout; the worker keeps computing and holds its slot.",
        },
        503: {"description": "No active model"},
        502: {"description": "Worker unreachable or errored"},
    },
    tags=["inference"],
    summary="Classify a feature vector",
)
async def infer(req: InferRequest) -> InferResponse:
    if req.timeout_ms is not None:
        timeout_ms = req.timeout_ms
    elif req.timeout_seconds is not None:
        timeout_ms = max(1, int(round(req.timeout_seconds * 1000)))
    else:
        timeout_ms = DEFAULT_TIMEOUT_MS
    return await service.infer(req.features, timeout_ms, req.slow_ms)


@app.post(
    "/admin/models",
    response_model=SwapResult,
    status_code=201,
    responses={
        409: {"description": "Version exists or swap conflict / stale expectation"},
        429: {"description": "Both model process slots are still occupied"},
        502: {"description": "Candidate load or smoke test failed; old version kept"},
        422: {"description": "Artifact is structurally invalid"},
    },
    tags=["admin"],
    summary="Upload a classifier and hot-swap it in",
)
async def upload_model(payload: ModelUpload) -> SwapResult:
    if not VERSION_RE.match(payload.version):
        raise HTTPException(
            status_code=422,
            detail="version must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        )
    try:
        validate_artifact(payload.model_dump())
    except ModelValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "invalid_artifact", "message": str(exc)},
        ) from exc

    target = STAGING_DIR / f"{payload.version}-{uuid.uuid4().hex[:12]}.json"
    try:
        save_artifact(str(target), payload.version, payload.model_dump())
    except (OSError, ModelValidationError) as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": "artifact_write_failed", "message": str(exc)},
        ) from exc

    try:
        result = await service.swap_in_path(
            version=payload.version,
            source_path=str(target),
            expected_active=payload.expected_active_version,
            test_features=payload.test_features,
            slow_load_ms=payload.slow_load_ms,
            simulate_load_failure=payload.simulate_load_failure,
        )
    finally:
        # The worker process holds its own loaded copy in memory; the staging
        # file is only needed for the load.  Published artifacts live under
        # ``models/<version>.json`` and are never overwritten by an upload.
        with contextlib.suppress(FileNotFoundError):
            target.unlink()
    return result


@app.get("/admin/versions", tags=["admin"], summary="Version registry")
def versions() -> Dict[str, Any]:
    snapshot = service.registry.snapshot()
    return {
        "active_version": snapshot["active_version"],
        "capacity": snapshot["capacity"],
        "slots_in_use": snapshot["slots_in_use"],
        "versions": sorted(
            snapshot["versions"].values(), key=lambda v: v.get("created_at", 0)
        ),
    }


def _shadow_to_view(ev: Any) -> ShadowView:
    return ShadowView(**ev.view())


def _shadow_to_summary(ev: Any) -> ShadowSummary:
    view = ev.view()
    return ShadowSummary(
        **{
            key: view[key]
            for key in ShadowSummary.model_fields
            if key in view
        }
    )


def _shadow_errors(exc: Exception) -> HTTPException:
    if isinstance(exc, ShadowRequestError):
        return HTTPException(
            status_code=422,
            detail={"error": "shadow_candidate_invalid", "message": str(exc)},
        )
    if isinstance(exc, NoActiveModel):
        return HTTPException(
            status_code=409,
            detail={"error": "no_active_model", "message": str(exc)},
        )
    if isinstance(exc, NoCapacity):
        return HTTPException(
            status_code=429,
            detail={
                "error": "capacity_exhausted",
                "message": str(exc),
                "active_version": service.registry.active_version(),
            },
            headers={"Retry-After": "1"},
        )
    if isinstance(exc, ShadowConflict):
        return HTTPException(
            status_code=409,
            detail={"error": "shadow_conflict", "message": str(exc)},
        )
    raise exc


@app.post(
    "/admin/shadow-evaluations",
    response_model=ShadowView,
    status_code=201,
    responses={
        409: {"description": "No active model, id conflict, or expected version mismatch"},
        422: {"description": "Candidate is dimensionally or categorically incompatible"},
        429: {"description": "Both model process slots are occupied; no slot for the shadow"},
    },
    tags=["shadow"],
    summary="Start a shadow evaluation of a candidate classifier",
)
async def create_shadow_evaluation(payload: ShadowCreateRequest) -> ShadowView:
    """Load a candidate in one free model slot and mirror new inference to it.

    The candidate never serves official traffic: `/infer` responses come from,
    and wait only for, the active version.  Each mirrored request is compared
    only after both versions actually returned, so an official 504 / client
    disconnect still counts once the worker finishes.  Sampling stops at
    ``sample_limit`` or on explicit stop; the result is reported after the
    sampled requests settle.  The slot is released only after the shadow
    process has exited.
    """
    if not VERSION_RE.match(payload.version):
        raise HTTPException(
            status_code=422,
            detail="version must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        )
    assert service.shadow is not None
    try:
        ev = await service.shadow.create(
            version=payload.version,
            weights=payload.weights,
            bias=payload.bias,
            labels=payload.labels,
            sample_limit=payload.sample_limit,
            test_features=payload.test_features,
            slow_load_ms=payload.slow_load_ms,
            expected_active_version=payload.expected_active_version,
        )
    except (ShadowRequestError, NoActiveModel, NoCapacity, ShadowConflict) as exc:
        raise _shadow_errors(exc) from exc
    return _shadow_to_view(ev)


@app.get(
    "/admin/shadow-evaluations",
    response_model=ShadowListResponse,
    tags=["shadow"],
    summary="List shadow evaluations",
)
def list_shadow_evaluations() -> ShadowListResponse:
    assert service.shadow is not None
    return ShadowListResponse(
        active_version=service.registry.active_version(),
        evaluations=[_shadow_to_summary(ev) for ev in service.shadow.list()],
    )


@app.get(
    "/admin/shadow-evaluations/{evaluation_id}",
    response_model=ShadowView,
    responses={404: {"description": "Unknown evaluation id"}},
    tags=["shadow"],
    summary="Shadow evaluation result (counts, per-request detail, reason)",
)
def get_shadow_evaluation(evaluation_id: str) -> ShadowView:
    assert service.shadow is not None
    ev = service.shadow.get(evaluation_id)
    if ev is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "shadow_not_found", "message": f"no evaluation {evaluation_id!r}"},
        )
    return _shadow_to_view(ev)


@app.post(
    "/admin/shadow-evaluations/{evaluation_id}/stop",
    response_model=ShadowStopResponse,
    responses={404: {"description": "Unknown evaluation id"}},
    tags=["shadow"],
    summary="Stop sampling; settle what was sampled, then report and free the slot",
)
async def stop_shadow_evaluation(evaluation_id: str) -> ShadowStopResponse:
    assert service.shadow is not None
    before = service.shadow.get(evaluation_id)
    if before is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "shadow_not_found", "message": f"no evaluation {evaluation_id!r}"},
        )
    already_terminal = before.state in ("completed", "failed")
    ev = service.shadow.request_stop(evaluation_id)
    assert ev is not None
    return ShadowStopResponse(
        id=ev.id,
        state=ev.state,
        accepted=not already_terminal,
        termination_reason=ev.termination_reason,
        termination_detail=ev.termination_detail,
        pending=ev.pending,
    )


@app.get(
    "/admin/status",
    response_model=StatusView,
    tags=["admin"],
    summary="Active version, in-flight counts and process states",
)
def status() -> StatusView:
    return service.status()
