# Unit tests for FluxGarage-style RoboEyes animations and gaze tracking
from ai_assistant.vision.robo_eyes import RoboEyes


def test_robo_eyes_gaze_lerp_and_moods() -> None:
    eyes = RoboEyes(width=640, height=360)
    eyes.set_gaze(1.0, -0.5)
    for _ in range(10):
        eyes.step(dt=0.05)

    assert eyes._gx > 0.7
    assert eyes._gy < -0.3

    for mood in ("default", "happy", "tired", "angry", "curious", "thinking"):
        eyes.set_mood(mood)  # type: ignore[arg-type]
        eyes.step(dt=0.03)
        frame = eyes.render(f"ADAM | {mood}")
        assert frame.shape == (360, 640, 3)
        assert int(frame.sum()) > 0


def test_robo_eyes_blink_cycle() -> None:
    eyes = RoboEyes(width=320, height=180)
    eyes.trigger_blink()
    min_open = 1.0
    for _ in range(30):
        eyes.step(dt=0.04)
        min_open = min(min_open, eyes._openness)
    assert min_open < 0.2
    assert eyes._openness > 0.9
