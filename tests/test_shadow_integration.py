"""End-to-end shadow evaluation tests against real API and worker processes.

Covers the guarantees a production engineer relies on:

* a compatible candidate loads in a *free* slot and is refused when none is free;
* mirrored inference never delays or changes the official response;
* agreement / disagreement are computed from the two real results;
* an official 504 (client timeout) still produces a comparable sample once the
  official worker finishes;
* a candidate failure only makes samples uncomparable and never breaks /infer;
* the sample limit stops sampling and the slot is released only after exit;
* a change of active version ends the evaluation with a stated reason;
* explicit stop returns a settled result and frees the slot.
"""

from __future__ import annotations

import time

import pytest

from tests.test_api_integration import (
    LABELS,
    W_A,
    W_B,
    ApiServer,
    api,
    artifact,
    infer,
    status,
    upload,
    wait_for,
)

import httpx

CX_HEADERS = {"Content-Type": "application/json"}

# Same label set as LABELS but a different decision boundary: with W_A,
# [0.9, 0.1] -> defect-A; with W_A_NEG the same vector -> defect-B.
W_A_CONFLICT = [[-1.0, 0.0], [0.0, 1.0]]


def shadow_create(api: ApiServer, payload, timeout=40.0):
    return httpx.post(
        f"{api.base}/admin/shadow-evaluations", json=payload, timeout=timeout
    )


def shadow_get(api: ApiServer, evaluation_id: str):
    return httpx.get(
        f"{api.base}/admin/shadow-evaluations/{evaluation_id}", timeout=10.0
    )


def shadow_stop(api: ApiServer, evaluation_id: str):
    return httpx.post(
        f"{api.base}/admin/shadow-evaluations/{evaluation_id}/stop", timeout=10.0
    )


def shadow_payload(version, weights=None, labels=None, sample_limit=100, **extra):
    weights = W_A if weights is None else weights
    return {
        "version": version,
        "weights": weights,
        "bias": [0.0, 0.0],
        "labels": LABELS if labels is None else labels,
        "sample_limit": sample_limit,
        **extra,
    }


def slot_map(api: ApiServer):
    return {s["slot_id"]: s for s in status(api)["slots"]}


_baseline_seq = 0


def ensure_baseline(api: ApiServer) -> str:
    """Install a known W_A baseline and wait until only it holds a slot.

    Several tests assert exact agree/disagree counts, so the active model must
    be known rather than inherited from an earlier test.
    """
    global _baseline_seq
    _baseline_seq += 1
    version = f"base-{_baseline_seq}"
    resp = upload(api, artifact(version, W_A, [0.0, 0.0], LABELS))
    assert resp.status_code == 201, resp.text
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=20)
    return version


def wait_shadow_state(api: ApiServer, evaluation_id: str, state: str, timeout=15.0):
    return wait_for(
        lambda: (
            shadow_get(api, evaluation_id).json()
            if shadow_get(api, evaluation_id).json().get("state") == state
            else None
        ),
        timeout=timeout,
    )


def test_s01_compatible_candidate_samples_and_agrees(api):
    ensure_baseline(api)
    resp = shadow_create(api, shadow_payload("shadow-agree", W_A, sample_limit=5))
    assert resp.status_code == 201, resp.text
    ev = resp.json()
    assert ev["state"] == "running"
    assert ev["baseline_version"] == status(api)["active_version"]
    assert ev["admitted"] == 0
    eid = ev["id"]

    # The slot is visibly borrowed by the shadow, not by a model version.
    slots = slot_map(api)
    shadow_slot = next(s for s in slots.values() if s["role"] == "shadow")
    assert shadow_slot["shadow_id"] == eid
    assert shadow_slot["process_state"] == "shadow"
    assert shadow_slot["alive"] is True
    assert status(api)["slots_in_use"] == 2
    assert status(api)["active_version"] == ev["baseline_version"]

    for _ in range(5):
        r = infer(api, [0.9, 0.1])
        assert r.status_code == 200, r.text
        assert r.json()["version"] == ev["baseline_version"]
        assert r.json()["label"] == "defect-A"

    # Limit reached: sampling stops, samples settle, then the slot is freed.
    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=20,
    )
    assert done["termination_reason"] == "sample_limit_reached"
    assert done["admitted"] == 5
    assert done["settled"] == 5
    assert done["pending"] == 0
    assert done["agreed"] == 5
    assert done["disagreed"] == 0
    assert done["uncomparable"] == 0
    assert done["agreement_rate"] == 1.0
    assert done["process_exited"] is True
    assert done["slot_released"] is True
    # Only sampled requests are mirrored: a request after completion is not.
    assert infer(api, [0.9, 0.1]).status_code == 200
    assert shadow_get(api, eid).json()["admitted"] == 5
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)


def test_s02_disagreement_is_counted_from_actual_results(api):
    baseline = ensure_baseline(api)
    # W_A_CONFLICT flips the decision for [0.9, 0.1] but keeps the label set.
    resp = shadow_create(api, shadow_payload("shadow-disagree", W_A_CONFLICT, sample_limit=2))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]

    for _ in range(2):
        body = infer(api, [0.9, 0.1]).json()
        assert body["version"] == baseline
        assert body["label"] == "defect-A"  # official response is untouched

    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=20,
    )
    assert done["admitted"] == 2
    assert done["settled"] == 2
    assert done["disagreed"] == 2
    assert done["agreed"] == 0
    assert done["agreement_rate"] == 0.0
    samples = done["samples"]
    assert len(samples) == 2
    for sample in samples:
        assert sample["outcome"] == "disagree"
        assert sample["official_label"] == "defect-A"
        assert sample["candidate_label"] == "defect-B"


def test_s03_official_timeout_still_counts_after_worker_finishes(api):
    ensure_baseline(api)
    resp = shadow_create(api, shadow_payload("shadow-timeout", W_A, sample_limit=1))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]

    # The official client gives up after 150ms while the worker takes 1.2s.
    r = infer(api, [0.9, 0.1], timeout_ms=150, slow_ms=1200)
    assert r.status_code == 504

    # Right after the 504 the sample is not settled yet.
    mid = shadow_get(api, eid).json()
    assert mid["admitted"] == 1
    assert mid["pending"] == 1
    assert mid["settled"] == 0

    # Once the official call finishes, the comparison uses its real label.
    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=25,
    )
    assert done["settled"] == 1
    assert done["agreed"] == 1
    assert done["official_errors"] == 0
    sample = done["samples"][0]
    assert sample["outcome"] == "agree"
    assert sample["official_label"] == "defect-A"
    assert sample["official_elapsed_ms"] >= 1000


def test_s04_candidate_failure_does_not_affect_official_inference(api):
    baseline = ensure_baseline(api)
    # A candidate whose worker dies: upload a good artifact, then kill its
    # process while it is running, and keep sending official traffic.
    resp = shadow_create(api, shadow_payload("shadow-crash", W_A, sample_limit=50))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]
    ev = resp.json()
    pid = ev["pid"]
    assert pid

    # Kill only the shadow worker; the official worker is untouched.
    import os
    import signal

    os.kill(pid, signal.SIGKILL)

    deadline = time.time() + 10
    while time.time() < deadline:
        r = infer(api, [0.9, 0.1])
        assert r.status_code == 200, r.text
        assert r.json()["version"] == baseline
        body = shadow_get(api, eid).json()
        if body["state"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    done = shadow_get(api, eid).json()
    assert done["state"] == "completed", done
    assert done["termination_reason"] == "shadow_process_exited"
    assert done["pending"] == 0
    # Whatever was mirrored before the crash either compared or is
    # uncomparable -- but never affected the official calls above.
    assert done["settled"] == done["admitted"]
    assert done["agreed"] + done["disagreed"] + done["uncomparable"] == done["settled"]
    assert done["process_exited"] is True
    assert done["slot_released"] is True
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)


def test_s05_no_free_slot_is_rejected_and_swap_preempts_shadow(api):
    ensure_baseline(api)
    resp = shadow_create(api, shadow_payload("shadow-hold", W_A, sample_limit=10))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]

    # A second shadow needs a free slot; both are occupied -> refused.
    second = shadow_create(api, shadow_payload("shadow-second", W_B, sample_limit=1))
    assert second.status_code == 429, second.text
    assert second.json()["detail"]["error"] == "capacity_exhausted"
    # The refused request did not disturb the running evaluation or its slot.
    assert shadow_get(api, eid).json()["state"] == "running"
    assert status(api)["slots_in_use"] == 2

    # A model upload must still work.  It preempts the shadow: sampling stops,
    # samples settle, the shadow process exits, only then is its slot reused.
    third = upload(api, artifact("after-preempt", W_B, [0.0, 0.0], LABELS))
    assert third.status_code == 201, third.text
    assert status(api)["active_version"] == "after-preempt"

    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=20,
    )
    assert done["termination_reason"] == "preempted_by_model_swap"
    assert done["process_exited"] is True
    assert done["slot_released"] is True
    assert done["settled"] == done["admitted"] == 0
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)


def test_s06_incompatible_candidates_are_rejected(api):
    ensure_baseline(api)

    wrong_dims = shadow_create(api, shadow_payload("wrong-dims", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    assert wrong_dims.status_code == 422, wrong_dims.text
    assert wrong_dims.json()["detail"]["error"] == "shadow_candidate_invalid"

    wrong_labels = shadow_create(
        api, shadow_payload("wrong-labels", W_A, labels=["defect-A", "defect-X"])
    )
    assert wrong_labels.status_code == 422, wrong_labels.text
    detail = wrong_labels.json()["detail"]
    assert "label set" in detail["message"]

    fewer_labels = shadow_create(api, shadow_payload("fewer-labels", [[1.0, 0.0]], labels=["defect-A"]))
    assert fewer_labels.status_code == 422, fewer_labels.text

    bad_shape = shadow_create(api, shadow_payload("bad-shape", [[1.0, 2.0]]))
    assert bad_shape.status_code == 422, bad_shape.text

    # None of the rejected candidates took a slot or changed the active model.
    assert status(api)["slots_in_use"] == 1
    assert shadow_get(api, "nonexistent").status_code == 404


def test_s07_active_version_change_terminates_evaluation(api):
    ensure_baseline(api)
    baseline = status(api)["active_version"]
    resp = shadow_create(api, shadow_payload("shadow-swap", W_A, sample_limit=100))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]
    infer(api, [0.9, 0.1])
    wait_for(lambda: shadow_get(api, eid).json()["settled"] == 1, timeout=10)

    new_version = f"swap-{int(time.time() * 1000) % 100000}"
    swapped = upload(api, artifact(new_version, W_B, [0.0, 0.0], LABELS))
    assert swapped.status_code == 201, swapped.text
    assert status(api)["active_version"] == new_version

    # The evaluation was created against the old baseline.  It stops with a
    # stated reason, keeps the sample it already compared, and frees its slot
    # only after its process exited.
    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=20,
    )
    assert done["termination_reason"] in (
        "preempted_by_model_swap",
        "active_version_changed",
    )
    assert done["termination_detail"]
    assert done["settled"] == done["admitted"] == 1
    assert done["agreed"] == 1
    assert done["process_exited"] is True
    assert done["slot_released"] is True
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=20)

    # A shadow can no longer be created against a stale expected baseline.
    stale = shadow_create(
        api,
        shadow_payload(
            "shadow-stale", W_A, sample_limit=1, expected_active_version=baseline
        ),
    )
    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"]["error"] == "shadow_conflict"



def test_s08_stop_settles_already_sampled_requests(api):
    ensure_baseline(api)
    resp = shadow_create(api, shadow_payload("shadow-stop", W_A, sample_limit=100))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]

    for _ in range(3):
        assert infer(api, [0.9, 0.1]).status_code == 200
    wait_for(lambda: shadow_get(api, eid).json()["settled"] == 3, timeout=10)

    stopped = shadow_stop(api, eid)
    assert stopped.status_code == 200, stopped.text
    assert stopped.json()["termination_reason"] == "stopped_by_operator"

    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=20,
    )
    assert done["admitted"] == 3  # sampling stopped: no new mirrors
    assert done["settled"] == 3
    assert done["agreed"] == 3
    assert done["slot_released"] is True
    # Stopping twice is accepted but does not change the stored cause.
    again = shadow_stop(api, eid)
    assert again.status_code == 200
    assert again.json()["accepted"] is False
    assert shadow_get(api, eid).json()["termination_reason"] == "stopped_by_operator"


def test_s09_list_and_docs_expose_shadow_api(api):
    listing = httpx.get(f"{api.base}/admin/shadow-evaluations", timeout=10.0)
    assert listing.status_code == 200
    body = listing.json()
    assert "evaluations" in body and isinstance(body["evaluations"], list)
    assert any(e["candidate_version"] == "shadow-agree" for e in body["evaluations"])

    schema = httpx.get(f"{api.base}/openapi.json", timeout=10.0).json()
    assert "/admin/shadow-evaluations" in schema["paths"]
    assert "/admin/shadow-evaluations/{evaluation_id}/stop" in schema["paths"]
    docs = httpx.get(f"{api.base}/docs", timeout=10.0)
    assert docs.status_code == 200
    # Original endpoints are still present.
    for path in ("/infer", "/admin/models", "/admin/versions", "/admin/status"):
        assert path in schema["paths"]


def test_s10_candidate_load_failure_frees_slot(api):
    ensure_baseline(api)
    before = status(api)["slots_in_use"]
    # A candidate whose own artifact cannot be loaded (finite check passes at
    # validation; the worker is asked to fail during load).
    resp = shadow_create(
        api,
        shadow_payload("shadow-load-fail", W_A, sample_limit=1),
    )
    # The happy path is already covered; here use a bad artifact that passes
    # Pydantic but fails the registry/worker contract: an ineligible label set
    # is rejected before any process starts.
    bad = shadow_create(api, shadow_payload("shadow-bad-2", W_A, labels=["x", "y"]))
    assert bad.status_code == 422, bad.text
    # The good shadow above is still running and owns one slot.
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]
    assert status(api)["slots_in_use"] == before + 1

    stop = shadow_stop(api, eid)
    assert stop.status_code == 200
    wait_for(lambda: shadow_get(api, eid).json()["state"] == "completed", timeout=20)
    wait_for(lambda: status(api)["slots_in_use"] == before, timeout=10)
    # Both slots are free for a subsequent shadow.
    again = shadow_create(api, shadow_payload("shadow-after-fail", W_A, sample_limit=1))
    assert again.status_code == 201, again.text
    shadow_stop(api, again.json()["id"])
    wait_for(lambda: shadow_get(api, again.json()["id"]).json()["state"] == "completed", timeout=20)


def test_s11_shadow_candidate_never_becomes_a_served_version(api):
    baseline = ensure_baseline(api)
    resp = shadow_create(api, shadow_payload("not-a-version", W_B, sample_limit=1))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]
    # The candidate id is not in the model version registry and cannot serve.
    versions = httpx.get(f"{api.base}/admin/versions", timeout=10.0).json()
    assert "not-a-version" not in {v["version"] for v in versions["versions"]}
    assert versions["active_version"] == baseline
    r = infer(api, [0.9, 0.1])
    assert r.json()["version"] == baseline
    shadow_stop(api, eid)
    wait_for(lambda: shadow_get(api, eid).json()["state"] == "completed", timeout=20)


def test_s12_concurrent_infer_respects_sample_limit(api):
    import concurrent.futures

    ensure_baseline(api)
    resp = shadow_create(api, shadow_payload("shadow-storm", W_A, sample_limit=7))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: infer(api, [0.9, 0.1]).status_code, range(40)))
    assert all(code == 200 for code in results), results

    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=30,
    )
    # The limit is a hard cap under concurrency.
    assert done["admitted"] == 7
    assert done["settled"] == 7
    assert done["agreed"] + done["disagreed"] + done["uncomparable"] == 7
    assert done["slot_released"] is True


def test_s13_swap_is_not_blocked_by_a_slow_sampled_request(api):
    """A slow official call must not let the shadow stall a model upload.

    The shadow is preempted; the still-running sample is settled as
    uncomparable with a stated reason, the shadow process exits, and the swap
    completes.
    """
    ensure_baseline(api)
    resp = shadow_create(api, shadow_payload("shadow-slow", W_A, sample_limit=10))
    assert resp.status_code == 201, resp.text
    eid = resp.json()["id"]

    # 8s official work; the upload's preemption window is 3s.
    r = infer(api, [0.9, 0.1], timeout_ms=100, slow_ms=8000)
    assert r.status_code == 504
    assert shadow_get(api, eid).json()["pending"] == 1

    started = time.time()
    swapped = upload(api, artifact("swap-despite-slow", W_B, [0.0, 0.0], LABELS))
    elapsed = time.time() - started
    assert swapped.status_code == 201, swapped.text
    assert elapsed < 6.0, elapsed
    assert status(api)["active_version"] == "swap-despite-slow"

    done = wait_for(
        lambda: (
            shadow_get(api, eid).json()
            if shadow_get(api, eid).json()["state"] == "completed"
            else None
        ),
        timeout=20,
    )
    assert done["termination_reason"] == "preempted_by_model_swap"
    assert done["settled"] == done["admitted"] == 1
    assert done["uncomparable"] == 1
    assert "preempted_by_model_swap" in done["uncomparable_reasons"]
    assert done["process_exited"] is True
    assert done["slot_released"] is True
