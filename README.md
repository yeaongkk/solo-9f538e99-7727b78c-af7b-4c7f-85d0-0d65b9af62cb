# Edge QC Classifier Inference Service

A FastAPI + NumPy inference service for an edge quality-control machine with a
hard constraint: **the machine can host at most two model processes**. Models
are replaced online — without dropping accepted inference and without ever
running a third model process.

```
POST /infer           classify a feature vector (with optional client timeout)
POST /admin/models    upload weights/bias/labels and hot-swap the model in
POST /admin/shadow-evaluations              start a shadow evaluation
GET  /admin/shadow-evaluations              list evaluations
GET  /admin/shadow-evaluations/{id}         result: counts + per-request detail
POST /admin/shadow-evaluations/{id}/stop    stop sampling, settle, report
GET  /admin/versions  version registry
GET  /admin/status    active version, in-flight counts, per-process state
GET  /healthz         liveness
GET  /docs            Swagger UI (interactive; shows every field)
```

## Running it

```bash
docker compose up --build
# API + Swagger UI:  http://localhost:8000/docs
# quick demo:        python examples/demo.py http://localhost:8000
```

Or without Docker:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
DATA_DIR=./data uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Tests (they start real API and model processes):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Model artifact

Each version is a linear classifier. 120 draws a class per row: `score =
weights @ features + bias`, and the highest-scoring label wins.

```json
{
  "version": "v2",
  "weights": [[1.2, -0.4, 0.0, 0.3],
              [-0.2, 0.9, 0.5, -0.1],
              [0.1, -0.8, 1.1, 0.2]],
  "bias": [-0.10, 0.05, -0.20],
  "labels": ["pass", "scratch", "dent"]
}
```

`weights` must be `n_classes x n_features`, `bias` must have `n_classes`
entries, and `labels` must be `n_classes` unique non-empty strings. Anything
else is rejected with 422 before a process is started.

`POST /admin/models` also accepts these optional fields:

| field | purpose |
| --- | --- |
| `test_features` | vector for the pre-activation smoke test (defaults to zeros) |
| `expected_active_version` | optimistic guard; 409 if the active version changed |
| `slow_load_ms` | demo: delay worker readiness to watch the old version serve |
| `simulate_load_failure` | demo: make the new worker report a load failure |

## The guarantees and how they are enforced

Each version runs in **its own OS process** (`python -m app.worker_launcher`,
its own process group, private loopback HTTP port). The API process is the only
owner of lifecycle decisions and keeps the registry in a
`multiprocessing.Manager`, so HTTP concurrency cannot race the accounting.
Two fixed slots, `slot-0` and `slot-1`, are the two-process budget.

```
(vacant) --reserve--> loading --commit--> active --retire--> draining --exit--> idle
                           └── load/test failed ──────────────> failed (slot freed)
```

* **At most two model processes.** A slot is reserved only when it is `idle`.
  It becomes `idle` only after the worker's OS process has exited *and* the
  slot's in-flight counter is zero. A `loading` candidate and the `active`
  version both occupy slots, so a third load gets 429 while a swap is in
  progress. The API refuses to start twice against the same data directory
  (file lock), so there is only ever one budget owner.
* **The old version serves during load.** Promotion is one atomic registry
  operation (`commit_swap`) performed only after the candidate answers a
  smoke-test inference. Until then traffic goes to the old process. A failed
  load or smoke test stops the candidate, frees its slot, and returns 502 with
  `fallback_version` = the still-active old version.
* **Accepted inference is pinned to its version.** `accept_work` reads the
  active version *and* increments that slot's in-flight counter in one lock.
  The returned version is used for the whole request. A swap commits
  afterwards, the request still executes on the process it was accepted for.
* **Timeouts do not end the work.** `timeout_ms` (or its seconds alias
  `timeout_seconds`, or the API's default) bounds only how long the caller
  waits. On expiry the client gets 504, but the worker call runs in a task
  shielded from the request timeout/cancellation, and the in-flight counter is
  decremented when the worker actually returns. A disconnected client behaves
  the same way.
* **The old process exits only after real work ends.** The drain loop stops and
  reaps a `draining` process only when its in-flight count is zero. Just after
  a 504 you will see the old version `draining` with `in_flight: 1`; the slot
  is not reusable yet.
* **A full machine refuses the third version, without touching the current
  one.** While both slots are occupied, uploads get 429 (after a short bounded
  wait for a drain that is already finishing). The active version is never
  stopped to make room.
* **Concurrent replacement of the same old version: at most one wins.** A swap
  claims its old version in the registry before starting a process. A second
  swap from the same old version gets 409 immediately and never spawns a
  process. A stale `expected_active_version` also yields 409.
* **Crashed workers are reclaimed.** If a worker dies unexpectedly, its slot
  is released and, if it was active, the service reports 503 (no active model)
  rather than routing to a dead process.

## Shadow evaluation

A production engineer can ask "how would this candidate change the live
defect decisions?" without giving the candidate any traffic and without
risking the official path.

`POST /admin/shadow-evaluations` accepts `weights`, `bias`, `labels`,
`sample_limit` and an optional `test_features` / `expected_active_version`. The
candidate must have **exactly the active version's feature width and label
set** (otherwise 422). It is loaded in a **free** process slot; when both slots
are occupied the request is refused immediately with **429** -- no waiting, and
the active or draining version is untouched.

While the evaluation runs:

* Only `/infer` requests **admitted after** the evaluation started are
  mirrored. Each mirror probe runs in its own task after the official worker
  call has been started. The official response never waits for, and never
  contains, the candidate's result.
* A sample is compared from the **two actual worker results**: `agree` when
  the labels match, `disagree` when they differ. If the official request got a
  504 or its client disconnected, the shielded official call still finishes
  inside its worker and the sample is still counted. A candidate error only
  makes that sample `uncomparable`; it cannot fail or delay `/infer`.
* `GET /admin/shadow-evaluations/{id}` returns `admitted`, `settled`,
  `agreed`, `disagreed`, `uncomparable` (with `uncomparable_reasons`),
  `agreement_rate` (over comparable samples) and the per-request detail.

Stopping and results:

| termination_reason | when |
| --- | --- |
| `sample_limit_reached` | the configured number of requests was mirrored |
| `stopped_by_operator` | `POST /admin/shadow-evaluations/{id}/stop` |
| `active_version_changed` | the in-service version changed |
| `shadow_process_exited` | the shadow worker process died unexpectedly |
| `preempted_by_model_swap` | an upload needed the slot the shadow borrowed |
| `api_shutting_down` | the API process is stopping |

On stop, sampling ends immediately, already-sampled requests are allowed to
settle (bounded by `SHADOW_SETTLE_TIMEOUT_SECONDS`; any that do not settle are
counted as `uncomparable` with reason `not_settled_before_timeout`), and only
then is the shadow process stopped. Its slot is released only after the OS
process has actually exited (`process_exited` / `slot_released` report this),
so the two-process cap is never exceeded. A model upload is never blocked by a
shadow: instead the shadow is preempted, settled and stopped first.

The evaluation is held in the API process (single-writer, like the registry);
results survive until the process restarts, and the most recent 100
evaluations are retained. `snapshot`-style persistence is intentionally not
added: a shadow sample is meaningless across a restart, since the baseline
version may have changed.

## Demo scenarios

1. **Normal swap.** Upload `examples/models/v1.json`, infer, upload `v2`,
   infer. `/admin/status` shows the previous version `draining` then `idle`.
2. **Load failure.** Upload with `"simulate_load_failure": true` (or send an
   inconsistent artifact). You get 502/422; the old version keeps answering,
   and the candidate's slot is immediately free again.
3. **Slow inference + timeout + capacity.** `POST /infer` with
   `{"features": [...], "slow_ms": 6000, "timeout_ms": 150}`. You get 504.
   `/admin/status` still shows `in_flight: 1`. Upload a new version — it
   becomes active and the slow version goes `draining`. A third upload returns
   429 while the slow computation still runs. After it finishes the slot is
   released and the upload succeeds.
4. **Shadow evaluation.** With a model active, create an evaluation with a
   compatible candidate and `sample_limit: 3`, then send three `/infer`
   requests. The official responses are unchanged; `GET
   /admin/shadow-evaluations/{id}` shows `agreed` / `disagreed` /
   `uncomparable` and the reason the evaluation ended. Try creating a second
   evaluation while the first owns the free slot: 429.

`python examples/demo.py <base-url>` runs all three end to end.

## Observations from the smoke runs

- Single request latency on loopback: ~5–7 ms end to end (worker computation
  itself is microseconds; this includes HTTP round trips).
- After a 504, the drain gate held the slot for the full remaining computation
  (verified: 429 until the slow request finished, then `idle`).
- SIGTERM with an in-flight request: the request completed with 200, the API
  exited 0/-15 cleanly, and no worker processes remained.

## Layout

```
app/
  main.py             API, swap orchestration, drain loop, status
  shadow.py           shadow evaluation: slot borrowing, mirrored probes, stats
  process_manager.py  shared registry/state machine + worker process handles
  worker.py           per-versionHTTP server (one process per version)
  worker_launcher.py  process entry point: load artifact, bind, serve, handshake
  models.py           artifact validation, NumPy scoring
tests/
  test_models.py          artifact validation + scoring
  test_registry.py        state machine, claims, drain gate, crash reclaim,
                          shadow slot accounting
  test_api_integration.py real API + real worker processes
  test_shadow_integration.py real shadow candidate process: agreement,
                          disagreement, 504 settlement, candidate crash,
                          429 capacity, swap preemption, stop/limit
examples/
  demo.py, models/*.json
```

## Configuration

| env var | default | meaning |
| --- | --- | --- |
| `DATA_DIR` | `/data` | models, staging, worker control dirs, instance lock |
| `DEFAULT_INFER_TIMEOUT_MS` | `5000` | client wait when `timeout_ms` is omitted |
| `SWAP_WAIT_SECONDS` | `3` | how long an upload waits for a draining slot before 429 |
| `SHUTDOWN_GRACE_SECONDS` | `20` | how long shutdown waits for in-flight work |
| `SHADOW_PROBE_TIMEOUT_SECONDS` | `30` | per-mirrored-request timeout for the candidate |
| `SHADOW_SETTLE_TIMEOUT_SECONDS` | `60` | how long a stop waits for sampled requests to settle |
| `SHADOW_MAX_CONCURRENCY` | `32` | in-flight mirror probes per API process |
| `BOOTSTRAP_VERSION` / `BOOTSTRAP_MODEL` | unset | optionally load one artifact at startup |
| `LOG_LEVEL` | `INFO` | logging |
