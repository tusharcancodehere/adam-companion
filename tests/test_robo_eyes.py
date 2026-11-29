# Unit and integration tests for RoboEyes rendering, animations, state mapping, and speed
import time
from typing import get_args

import numpy as np

from ai_assistant.main import _EyeTransitionState, _resolve_eye_state
from ai_assistant.vision import EyeAnimation, EyeMood, RecognitionResult, RoboEyes


def test_robo_eyes_gaze_lerp_and_moods() -> None:
    eyes = RoboEyes(width=640, height=360)
    eyes.set_gaze(1.0, -0.5)
    for _ in range(10):
        eyes.step(dt=0.05)

    assert eyes._gx > 0.7
    assert eyes._gy < -0.3

    # Clamping bounds check
    eyes.set_gaze(5.0, -5.0)
    for _ in range(25):
        eyes.step(dt=0.05)
    assert -1.0 <= eyes._gx <= 1.0
    assert -1.0 <= eyes._gy <= 1.0

    eyes.set_gaze(0.0, 0.0)
    for _ in range(15):
        eyes.step(dt=0.05)

    settled_frames: dict[str, np.ndarray] = {}
    all_moods = get_args(EyeMood)
    assert len(all_moods) == 14
    for mood in all_moods:
        eyes.set_mood(mood)
        for _ in range(25):
            eyes.step(dt=0.03)
        frame = eyes.render(f"ADAM | {mood}")
        assert frame.shape == (360, 640, 3)
        assert frame.dtype == np.uint8
        assert int(frame.sum()) > 0
        settled_frames[mood] = frame.copy()

    # Every mood must produce a distinct visual output
    mood_list = list(settled_frames.keys())
    for i, m1 in enumerate(mood_list):
        for m2 in mood_list[i + 1 :]:
            assert not np.array_equal(settled_frames[m1], settled_frames[m2]), (
                f"Moods {m1} and {m2} rendered identically"
            )


def test_robo_eyes_blink_cycle() -> None:
    eyes = RoboEyes(width=320, height=180)
    eyes.trigger_blink()
    min_open = 1.0
    for _ in range(30):
        eyes.step(dt=0.04)
        min_open = min(min_open, eyes._openness)
    assert min_open < 0.2
    assert eyes._openness > 0.9


def test_robo_eyes_smooth_mood_tweening() -> None:
    eyes = RoboEyes(width=640, height=360)
    eyes.set_mood("default")
    for _ in range(30):
        eyes.step(dt=0.03)
    f_default = eyes.render().copy()

    eyes.set_mood("surprised")
    eyes.step(dt=0.016)
    f_mid = eyes.render().copy()

    for _ in range(40):
        eyes.step(dt=0.03)
    f_surprised = eyes.render().copy()

    diff_from_start = float(np.abs(f_mid.astype(np.int16) - f_default.astype(np.int16)).mean())
    diff_from_end = float(np.abs(f_mid.astype(np.int16) - f_surprised.astype(np.int16)).mean())
    assert diff_from_start > 0.05
    assert diff_from_end > 0.05


def test_robo_eyes_one_shot_animations() -> None:
    eyes = RoboEyes(width=640, height=360)
    eyes._next_blink_at = 999.0
    for _ in range(30):
        eyes.step(dt=0.03)
    baseline = eyes.render().copy()

    for anim in get_args(EyeAnimation):
        eyes.play_animation(anim, duration=0.40)
        # Step to peak of animation (~0.10s for double_blink dip, ~0.20s for others)
        step_target = 0.10 if anim == "double_blink" else 0.18
        steps = max(1, int(round(step_target / 0.02)))
        for _ in range(steps):
            eyes.step(dt=0.02)
        mid_frame = eyes.render().copy()
        assert not np.array_equal(mid_frame, baseline), f"Animation {anim} did not mutate frame"

        # Step past completion and verify clean settle
        for _ in range(35):
            eyes.step(dt=0.03)
        assert eyes._anim_name is None


def test_robo_eyes_speaking_listening_and_zero_ghosting() -> None:
    eyes = RoboEyes(width=640, height=360)
    eyes._next_blink_at = 999.0
    for _ in range(25):
        eyes.step(dt=0.03)
    f_idle = eyes.render().copy()

    # Decoupled speaking equalizer animates independently of mood
    eyes.set_speaking(True, level=0.8)
    for _ in range(8):
        eyes.step(dt=0.03)
    f_spk1 = eyes.render().copy()
    for _ in range(5):
        eyes.step(dt=0.03)
    f_spk2 = eyes.render().copy()
    assert not np.array_equal(f_spk1, f_idle)
    assert not np.array_equal(f_spk1, f_spk2)

    # Listening pulse is distinct from silent idle
    eyes.set_speaking(False)
    eyes.set_listening(True)
    for _ in range(25):
        eyes.step(dt=0.03)
    f_listen = eyes.render().copy()
    assert not np.array_equal(f_listen, f_idle)

    # Zero ghosting after disabling overlays and simulating external PiP mutation
    eyes.set_listening(False)
    eyes.set_mood("excited")
    for _ in range(20):
        eyes.step(dt=0.03)
    frame_dirty = eyes.render("STATUS")
    frame_dirty[10:80, 10:120] = (200, 200, 200)

    eyes.set_mood("default")
    for _ in range(30):
        eyes.step(dt=0.03)
    frame_clean = eyes.render()
    assert np.all(frame_clean[10:80, 10:120] == np.array(eyes.bg_color, dtype=np.uint8))


def test_robo_eyes_resolutions() -> None:
    for w, h in ((320, 180), (640, 360), (1280, 720), (1920, 1080)):
        eyes = RoboEyes(width=w, height=h)
        eyes.set_mood("happy")
        eyes.set_speaking(True, level=0.6)
        eyes.step(dt=0.02)
        frame = eyes.render("ADAM | TEST")
        assert frame.shape == (h, w, 3)
        assert frame.dtype == np.uint8
        assert int(frame.sum()) > 0


def test_robo_eyes_render_is_fast() -> None:
    eyes = RoboEyes(width=1280, height=720)
    eyes.set_speaking(True, level=0.75)
    moods = get_args(EyeMood)
    # Warmup
    for _ in range(5):
        eyes.step(dt=1 / 60)
        eyes.render("ADAM")

    t0 = time.perf_counter()
    frames = 42
    for i in range(frames):
        eyes.set_mood(moods[i % len(moods)])
        eyes.step(dt=1 / 60)
        eyes.render("ADAM | TUSHAR (98%) | SPEAKING | [C] PiP [Q] Quit")
    avg_ms = (time.perf_counter() - t0) / frames * 1000.0
    assert avg_ms < 15.0, f"Render too slow: {avg_ms:.2f} ms"


def test_main_eye_state_mapping() -> None:
    tracker = _EyeTransitionState()
    no_face = RecognitionResult(status="no_face", user_id=None, name="NO FACE", confidence=0.0)
    verifying = RecognitionResult(
        status="verifying", user_id=None, name="Alice", confidence=62.0, bbox=(10, 10, 80, 80)
    )
    unknown = RecognitionResult(
        status="unknown", user_id=None, name="UNKNOWN", confidence=30.0, bbox=(10, 10, 80, 80)
    )
    locked = RecognitionResult(
        status="locked", user_id=1, name="Alice", confidence=95.0, bbox=(10, 10, 80, 80)
    )

    # Initial no_face -> default + listening
    mood, anim, spk, lst = _resolve_eye_state("listening", no_face, 1.0, tracker)
    assert (mood, anim, spk, lst) == ("default", None, False, True)

    # Prolonged no_face (>20s) -> sleepy
    mood, anim, spk, lst = _resolve_eye_state("listening", no_face, 22.0, tracker)
    assert (mood, anim, spk, lst) == ("sleepy", None, False, False)

    # Verifying -> scanning, unknown -> skeptical
    mood, _, _, lst = _resolve_eye_state("listening", verifying, 23.0, tracker)
    assert mood == "scanning" and lst is True
    mood, _, _, _ = _resolve_eye_state("listening", unknown, 24.0, tracker)
    assert mood == "skeptical"

    # Transition to locked -> wink greeting + excited window, then steady curious
    mood, anim, _, _ = _resolve_eye_state("listening", locked, 25.0, tracker)
    assert (mood, anim) == ("excited", "wink")
    mood, anim, _, _ = _resolve_eye_state("listening", locked, 27.0, tracker)
    assert (mood, anim) == ("curious", None)

    # Thinking and speaking states
    mood, _, spk, lst = _resolve_eye_state("thinking", locked, 28.0, tracker)
    assert (mood, spk, lst) == ("thinking", False, False)
    mood, _, spk, lst = _resolve_eye_state("speaking", locked, 29.0, tracker)
    assert (mood, spk, lst) == ("happy", True, False)

    # Error / offline-fallback state
    tracker.error_until = 33.0
    mood, _, spk, _ = _resolve_eye_state("speaking", locked, 30.0, tracker)
    assert (mood, spk) == ("sad", True)
    mood, _, spk, _ = _resolve_eye_state("listening", locked, 31.0, tracker)
    assert (mood, spk) == ("surprised", False)
