"""Top confidence meter HUD overlay for the 720p30fps camera feed."""

import cv2
import numpy as np

from ai_assistant.vision.recognizer import RecognitionResult


def _confidence_color(confidence: float) -> tuple[int, int, int]:
    """Return BGR color: green (>=80%), amber (60-79%), red (<60%)."""
    if confidence >= 80.0:
        return (80, 220, 100)
    if confidence >= 60.0:
        return (40, 190, 255)
    return (70, 80, 240)


def draw_confidence_hud(
    frame: np.ndarray,
    result: RecognitionResult,
    fps: float,
    device_label: str,
    model_label: str,
) -> np.ndarray:
    """Render the top confidence meter bar, identity badge, and face box onto a 720p frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Translucent top banner (64px tall)
    banner_h = 64
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    color = _confidence_color(result.confidence)

    # Left: Identity & state
    badge_text = f"{result.name}  [{result.status.upper()}]"
    cv2.putText(
        canvas,
        badge_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        color if result.user_id is not None else (210, 215, 225),
        2,
        cv2.LINE_AA,
    )

    # Center: Confidence meter bar (0% - 100%)
    bar_x = int(w * 0.36)
    bar_y = 20
    bar_w = int(w * 0.28)
    bar_h = 22
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 60, 72), -1)

    fill_w = int(bar_w * max(0.0, min(100.0, result.confidence)) / 100.0)
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)

    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (130, 138, 155), 1)
    cv2.putText(
        canvas,
        f"{result.confidence:5.1f}%",
        (bar_x + bar_w + 14, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (240, 245, 250),
        2,
        cv2.LINE_AA,
    )

    # Right: FPS, compute device, and active Gemini model
    telemetry = f"{fps:4.1f} FPS | {device_label.upper()} | {model_label}"
    (tw, _), _ = cv2.getTextSize(telemetry, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(
        canvas,
        telemetry,
        (w - tw - 20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (185, 195, 210),
        1,
        cv2.LINE_AA,
    )

    # Face bounding box
    if result.bbox is not None:
        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    return canvas


if __name__ == "__main__":
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    sample = RecognitionResult(
        status="locked",
        user_id=1,
        name="TUSHAR",
        confidence=91.4,
        bbox=(440, 160, 840, 580),
    )
    rendered = draw_confidence_hud(blank, sample, 30.0, "cuda", "gemini-2.5-flash")
    assert rendered.shape == (720, 1280, 3)
    print(f"hud.py self-test passed: rendered shape={rendered.shape}")
