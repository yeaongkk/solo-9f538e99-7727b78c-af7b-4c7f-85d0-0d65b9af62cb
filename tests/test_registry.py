"""Unit tests for the shared registry state machine, including the drain gate."""

from __future__ import annotations

import multiprocessing

import pytest

from app.process_manager import (
    VERSION_ACTIVE,
    VERSION_FAILED,
    VERSION_RETIRED,
    FeatureMismatch,
    NoActiveModel,
    NoCapacity,
    Registry,
    SwapConflict,
)


@pytest.fixture(scope="module")
def manager():
    ctx = multiprocessing.get_context("fork")
    mgr = ctx.Manager()
    yield mgr
    mgr.shutdown()


@pytest.fixture()
def registry(manager):
    reg = Registry(manager)
    yield reg
    # Clear state between tests so the shared manager stays pristine.
    for slot in list(reg._slots.keys()):
        reg._slots[slot] = {
            "slot_id": slot,
            "version": None,
            "process_state": "idle",
            "pid": None,
            "in_flight": 0,
            "accepted": 0,
            "completed": 0,
            "started_at": None,
            "idle_since": 0.0,
            "generation": reg._slots[slot]["generation"],
        }
    for version in list(reg._versions.keys()):
        del reg._versions[version]
    for key in list(reg._claims.keys()):
        del reg._claims[key]
    reg._state["active_version"] = None


def _load(reg: Registry, version: str) -> str:
    slot = reg.reserve_any_slot(version)
    reg.set_pid(version, 1000)
    return slot


def _activate(reg: Registry, version: str, old: str | None = None, token: str = "t") -> None:
    reg.begin_swap(old, token)
    reg.mark_candidate_tested(version)
    reg.commit_swap(version, old, token)


def test_first_load_claims_none_and_activates(registry):
    slot = _load(registry, "v1")
    assert slot == "slot-0"
    registry.mark_candidate_tested("v1")
    old = registry.begin_swap(None, "tok")
    registry.commit_swap("v1", old, "tok")
    assert registry.active_version() == "v1"
    assert registry.version_info("v1")["state"] == VERSION_ACTIVE
    assert registry.snapshot()["slots_in_use"] == 1


def test_second_swap_retires_old_but_keeps_slot_until_drained(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    assert registry.active_version() == "v2"
    assert registry.version_info("v1")["state"] == VERSION_RETIRED
    assert registry.snapshot()["slots_in_use"] == 2  # v1 still draining
    assert not registry.has_capacity()

    slot = registry.version_info("v1")["slot_id"]
    # In-flight work blocks release.
    version, _ = registry.accept_work()
    assert version == "v2"
    assert registry.release_slot(slot, "v1", process_exited=True) is True  # no in-flight on v1
    registry.complete_work("v2")


def test_no_capacity_when_both_slots_held(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")
    with pytest.raises(NoCapacity):
        registry.reserve_any_slot("v3")
    # The current version is untouched.
    assert registry.active_version() == "v2"


def test_in_flight_request_blocks_slot_release(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    # A request accepted on v1 *before* the swap is counted on v1.
    # (Simulated here by accepting on v1 while it was active is not possible
    # after commit, so drive the counter the way the API does.)
    registry._slots["slot-0"] = {**registry._slots["slot-0"], "in_flight": 1}
    assert registry.release_slot("slot-0", "v1", process_exited=True) is False
    assert registry.release_slot("slot-0", "v1", process_exited=False) is False
    registry.complete_work("v1")
    assert registry.release_slot("slot-0", "v1", process_exited=True) is True
    assert registry.has_capacity()


def test_concurrent_swap_claim_allows_one_winner(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    assert registry.begin_swap("v1", "a") == "v1"
    with pytest.raises(SwapConflict, match="already in progress"):
        registry.begin_swap("v1", "b")
    registry.end_swap("v1", "a")
    assert registry.begin_swap("v1", "b") == "v1"


def test_stale_expected_version_is_conflict(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    with pytest.raises(SwapConflict, match="precondition"):
        registry.begin_swap("v0", "token")


def test_commit_requires_smoke_test(registry):
    _load(registry, "v1")
    registry.begin_swap(None, "t")
    with pytest.raises(SwapConflict, match="smoke test"):
        registry.commit_swap("v1", None, "t")


def test_failed_candidate_frees_slot_and_can_be_retried(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.begin_swap("v1", "t")
    _load(registry, "bad")
    registry.fail_candidate("bad", "boom")
    registry.end_swap("v1", "t")

    info = registry.version_info("bad")
    assert info["state"] == VERSION_FAILED
    assert info["error"] == "boom"
    assert registry.has_capacity()
    assert registry.active_version() == "v1"

    registry.begin_swap("v1", "t2")
    _load(registry, "bad")  # retry allowed, keeps previous error
    assert registry.version_info("bad")["attempt"] == 2
    registry.end_swap("v1", "t2")


def test_duplicate_live_version_rejected(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    with pytest.raises(SwapConflict, match="already exists"):
        registry.reserve_any_slot("v1")


def test_accepted_work_is_pinned_to_active_version(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    version, slot = registry.accept_work()
    assert (version, slot) == ("v1", "slot-0")

    _load(registry, "v2")
    _activate(registry, "v2", old="v1")
    # The pre-existing in-flight count belongs to v1, not the new active.
    assert registry.version_in_flight("v1") == 1
    assert registry.version_in_flight("v2") == 0
    registry.complete_work("v1")
    assert registry.version_in_flight("v1") == 0


def test_feature_mismatch_does_not_count_in_flight(registry):
    _load(registry, "v1")
    registry.set_model_shape("v1", 3, 2)
    _activate(registry, "v1")
    with pytest.raises(FeatureMismatch):
        registry.accept_work(2)
    assert registry.version_in_flight("v1") == 0
    version, _ = registry.accept_work(3)
    assert version == "v1"


def test_inference_without_model_is_rejected(registry):
    with pytest.raises(NoActiveModel):
        registry.accept_work()


def test_dead_active_worker_releases_slot(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.accept_work()
    registry.settle_dead_worker("v1")
    assert registry.fail_active("v1", "crashed") is True
    assert registry.active_version() is None
    assert registry.has_capacity()
    assert registry.version_info("v1")["state"] == VERSION_FAILED


# ---------------------------------------------------------------------------
# Shadow slot accounting (shares the same two-process budget)
# ---------------------------------------------------------------------------


def test_shadow_reserves_only_idle_slot_and_is_not_a_version(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    slot_id = registry.reserve_shadow_slot("eval-1", "cand")
    assert slot_id == "slot-1"
    snapshot = registry.snapshot()
    # The candidate never enters the model version registry.
    assert "cand" not in snapshot["versions"]
    shadow_slot = next(s for s in snapshot["slots"] if s["slot_id"] == slot_id)
    assert shadow_slot["role"] == "shadow"
    assert shadow_slot["process_state"] == "shadow"
    assert shadow_slot["shadow_id"] == "eval-1"
    assert snapshot["slots_in_use"] == 2
    # An active version is unaffected by the shadow reservation.
    assert registry.active_version() == "v1"


def test_shadow_refused_when_no_slot_free(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")
    with pytest.raises(NoCapacity):
        registry.reserve_shadow_slot("eval-1", "cand")
    assert registry.active_version() == "v2"


def test_shadow_slots_are_bounded_by_the_two_process_cap(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.reserve_shadow_slot("eval-1", "cand")
    # The active version plus one shadow already use both slots.
    with pytest.raises(NoCapacity):
        registry.reserve_shadow_slot("eval-2", "cand2")


def test_shadow_slot_release_requires_exit_and_zero_probes(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    slot_id = registry.reserve_shadow_slot("eval-1", "cand")
    assert registry.shadow_probe_started(slot_id, "eval-1") is True
    # A live process cannot release the slot, and neither can a probe.
    assert registry.release_shadow_slot(slot_id, "eval-1", process_exited=False) is False
    assert registry.release_shadow_slot(slot_id, "eval-1", process_exited=True) is False
    registry.shadow_probe_completed(slot_id, "eval-1")
    assert registry.release_shadow_slot(slot_id, "eval-1", process_exited=True) is True
    snapshot = registry.snapshot()
    released = next(s for s in snapshot["slots"] if s["slot_id"] == slot_id)
    assert released["process_state"] == "idle"
    assert released["role"] == "model"
    assert released["shadow_id"] is None
    assert registry.has_capacity()
    # Once released, a normal model swap can use the slot again.
    registry.begin_swap("v1", "tok")
    assert registry.reserve_any_slot("v2") == slot_id
    registry.end_swap("v1", "tok")


def test_shadow_slot_blocks_model_swap_until_released(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    slot_id = registry.reserve_shadow_slot("eval-1", "cand")
    with pytest.raises(NoCapacity):
        registry.reserve_any_slot("v2")
    registry.release_shadow_slot(slot_id, "eval-1", process_exited=True)
    registry.begin_swap("v1", "tok")
    assert registry.reserve_any_slot("v2") == slot_id
    registry.end_swap("v1", "tok")


def test_shadow_release_ignores_wrong_owner(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    slot_id = registry.reserve_shadow_slot("eval-1", "cand")
    assert registry.shadow_probe_started(slot_id, "other") is False
    assert registry.release_shadow_slot(slot_id, "other", process_exited=True) is False
    assert registry.release_shadow_slot(slot_id, "eval-1", process_exited=True) is True
