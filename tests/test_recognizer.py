# Unit tests for deterministic face matching, first-seen lock, margin rejection, and hysteresis
from types import SimpleNamespace

import numpy as np

from ai_assistant.vision.recognizer import FaceMatcher, select_primary_face


def _unit_vec(seed: int) -> np.ndarray:
    vec = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return vec / np.linalg.norm(vec)


def test_matcher_locks_and_unlocks_with_hysteresis() -> None:
    alice = _unit_vec(1)
    bob = _unit_vec(2)
    matcher = FaceMatcher(
        enrolled=[(1, "Alice", alice), (2, "Bob", bob)],
        lock_frames=3,
        unlock_frames=2,
    )

    r1 = matcher.step(alice)
    r2 = matcher.step(alice)
    r3 = matcher.step(alice)
    assert r1.status == "verifying"
    assert r2.status == "verifying"
    assert r3.status == "locked"
    assert r3.name == "Alice"
    # After 3 frames of EMA (alpha=0.35) from 0%, confidence reaches ~72.5%
    assert r3.confidence > 70.0

    # 1 missed frame stays locked; 2nd missed frame unlocks to no_face
    assert matcher.step(None).status == "locked"
    assert matcher.step(None).status == "no_face"


def test_matcher_rejects_ambiguous_margin() -> None:
    v1 = _unit_vec(10)
    v2 = v1.copy()
    v2[0] += 0.01
    v2 /= np.linalg.norm(v2)

    matcher = FaceMatcher(
        enrolled=[(1, "UserA", v1), (2, "UserB", v2)],
        margin_threshold=0.08,
    )
    res = matcher.step(v1)
    assert res.status == "unknown"
    assert res.user_id is None


def test_select_primary_face_keeps_first_seen_target() -> None:
    # First-seen small face at (100, 100), second larger face at (500, 300)
    first = SimpleNamespace(bbox=(80, 80, 120, 120))
    second_huge = SimpleNamespace(bbox=(400, 200, 600, 400))

    initial = select_primary_face([first], None)
    assert initial is first

    # Even when a much larger face enters far away, stay locked on first-seen center (100, 100)
    tracked = select_primary_face([second_huge, first], (100.0, 100.0))
    assert tracked is first


def test_matcher_unlocks_stranger_and_ignores_single_missed_frame() -> None:
    alice = _unit_vec(11)
    stranger = -alice
    matcher = FaceMatcher(enrolled=[(1, "Alice", alice)], lock_frames=3, unlock_frames=3)

    for _ in range(3):
        res = matcher.step(alice)
    assert res.status == "locked"

    # Single missed frame followed by Alice must stay locked (no re-verifying/wink jitter)
    assert matcher.step(None).status == "locked"
    after_jitter = matcher.step(alice)
    assert after_jitter.status == "locked"
    assert after_jitter.user_id == 1

    # Consecutive stranger frames unlock after unlock_frames
    assert matcher.step(stranger).status == "locked"
    assert matcher.step(stranger).status == "locked"
    unlocked = matcher.step(stranger)
    assert unlocked.status == "unknown"
    assert unlocked.user_id is None
