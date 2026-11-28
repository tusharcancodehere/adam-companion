# FluxGarage/RoboEyes-inspired full-screen OpenCV eye renderer with gaze & thinking anims
import math
import random
import time
from typing import Literal

import cv2
import numpy as np

EyeMood = Literal["default", "happy", "tired", "angry", "curious", "thinking"]


def _draw_rounded_rect(
    img: np.ndarray, x: int, y: int, w: int, h: int, r: int, color: tuple[int, int, int]
) -> None:
    if w <= 0 or h <= 0:
        return
    r = max(0, min(r, w // 2, h // 2))
    if r == 0:
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1, cv2.LINE_AA)
        return
    # Core cross rectangles + four corner circles for crisp rounded OLED eyes
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    cv2.circle(img, (x + r, y + r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + w - r, y + r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + r, y + h - r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + w - r, y + h - r), r, color, -1, cv2.LINE_AA)


class RoboEyes:
    # Smoothly animated dual robot eyes that track a target face and express AI state
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        eye_color: tuple[int, int, int] = (255, 232, 56),
        bg_color: tuple[int, int, int] = (10, 12, 18),
    ) -> None:
        self.width = width
        self.height = height
        self.eye_color = eye_color
        self.bg_color = bg_color
        self.mood: EyeMood = "default"
        # Normalized gaze [-1.0 .. 1.0]
        self._target_gx = 0.0
        self._target_gy = 0.0
        self._gx = 0.0
        self._gy = 0.0
        # Blink & idle timers
        self._openness = 1.0
        self._blink_phase = 0  # 0=open, 1=closing, 2=opening
        self._next_blink_at = time.monotonic() + random.uniform(2.5, 5.0)
        self._next_idle_at = time.monotonic() + 1.5
        self._idle_gx = 0.0
        self._idle_gy = 0.0

    def set_gaze(self, norm_x: float, norm_y: float) -> None:
        # Clamp normalized target gaze to [-1, 1]
        self._target_gx = max(-1.0, min(1.0, norm_x))
        self._target_gy = max(-1.0, min(1.0, norm_y))

    def set_mood(self, mood: EyeMood) -> None:
        self.mood = mood

    def trigger_blink(self) -> None:
        if self._blink_phase == 0:
            self._blink_phase = 1

    def step(self, dt: float = 1 / 30, idle: bool = False) -> None:
        now = time.monotonic()
        # Handle randomized auto-blinking
        if self._blink_phase == 0 and now >= self._next_blink_at:
            self._blink_phase = 1
        if self._blink_phase == 1:
            self._openness = max(0.05, self._openness - dt * 11.0)
            if self._openness <= 0.06:
                self._blink_phase = 2
        elif self._blink_phase == 2:
            self._openness = min(1.0, self._openness + dt * 10.0)
            if self._openness >= 0.99:
                self._openness = 1.0
                self._blink_phase = 0
                self._next_blink_at = now + random.uniform(2.4, 5.2)

        # Thinking animation: eyes glance upward and sweep smoothly side-to-side
        if self.mood == "thinking":
            gx_goal = math.sin(now * 3.4) * 0.45
            gy_goal = -0.35 + math.cos(now * 2.2) * 0.12
        elif idle:
            if now >= self._next_idle_at:
                self._idle_gx = random.uniform(-0.55, 0.55)
                self._idle_gy = random.uniform(-0.25, 0.25)
                self._next_idle_at = now + random.uniform(1.4, 3.2)
            gx_goal, gy_goal = self._idle_gx, self._idle_gy
        else:
            gx_goal, gy_goal = self._target_gx, self._target_gy

        # Smooth exponential gaze interpolation
        alpha = min(1.0, dt * 9.0)
        self._gx += (gx_goal - self._gx) * alpha
        self._gy += (gy_goal - self._gy) * alpha

    def render(self, status_text: str = "") -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), self.bg_color, dtype=np.uint8)
        now = time.monotonic()
        base_w = int(self.width * 0.145)
        base_h = int(self.height * 0.30)
        gap = int(self.width * 0.07)
        radius = int(base_w * 0.26)
        max_shift_x = int(self.width * 0.16)
        max_shift_y = int(self.height * 0.12)

        cx = self.width // 2 + int(self._gx * max_shift_x)
        cy = int(self.height * 0.47) + int(self._gy * max_shift_y)

        # Subtle breathing/pulse on eye height while thinking
        pulse = 1.0 + (0.06 * math.sin(now * 6.0) if self.mood == "thinking" else 0.0)
        left_h = max(12, int(base_h * self._openness * pulse))
        right_h = max(
            12, int(base_h * self._openness * (1.08 if self.mood == "curious" else pulse))
        )

        lx = cx - gap // 2 - base_w
        rx = cx + gap // 2
        ly = cy - left_h // 2
        ry = cy - right_h // 2

        _draw_rounded_rect(canvas, lx, ly, base_w, left_h, radius, self.eye_color)
        _draw_rounded_rect(canvas, rx, ry, base_w, right_h, radius, self.eye_color)

        # Mood eyelid masks drawn in bg_color
        if self.mood == "happy" and self._openness > 0.4:
            for ex, ey, eh in ((lx, ly, left_h), (rx, ry, right_h)):
                cv2.ellipse(
                    canvas,
                    (ex + base_w // 2, ey + eh + 10),
                    (base_w // 2 + 6, eh // 2),
                    0,
                    180,
                    360,
                    self.bg_color,
                    -1,
                    cv2.LINE_AA,
                )
        elif self.mood == "tired":
            lid = int(base_h * 0.35)
            cv2.rectangle(canvas, (lx - 2, ly - 2), (lx + base_w + 2, ly + lid), self.bg_color, -1)
            cv2.rectangle(canvas, (rx - 2, ry - 2), (rx + base_w + 2, ry + lid), self.bg_color, -1)
        elif self.mood == "angry":
            pts_l = np.array(
                [
                    [lx - 2, ly - 2],
                    [lx + base_w + 2, ly - 2],
                    [lx + base_w + 2, ly + int(left_h * 0.35)],
                ]
            )
            pts_r = np.array(
                [[rx - 2, ry - 2], [rx + base_w + 2, ry - 2], [rx - 2, ry + int(right_h * 0.35)]]
            )
            cv2.fillPoly(canvas, [pts_l, pts_r], self.bg_color)
        elif self.mood == "thinking":
            # Animated 3-dot thinking indicator below the eyes while gathering API answer
            for i in range(3):
                phase = (math.sin(now * 6.0 - i * 0.9) + 1.0) * 0.5
                dot_r = int(5 + phase * 5)
                dx = self.width // 2 + (i - 1) * 32
                dy = cy + base_h // 2 + 48
                col = tuple(int(c * (0.45 + 0.55 * phase)) for c in self.eye_color)
                cv2.circle(canvas, (dx, dy), dot_r, col, -1, cv2.LINE_AA)

        if status_text:
            (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.putText(
                canvas,
                status_text,
                ((self.width - tw) // 2, self.height - 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (140, 155, 175),
                1,
                cv2.LINE_AA,
            )
        return canvas


if __name__ == "__main__":
    eyes = RoboEyes()
    eyes.set_gaze(0.8, -0.3)
    for mood in ("default", "happy", "curious", "thinking"):
        eyes.set_mood(mood)  # type: ignore[arg-type]
        eyes.step(dt=0.05)
        frame = eyes.render(f"ADAM | {mood.upper()}")
        assert frame.shape == (720, 1280, 3)
        assert int(frame.sum()) > 0
    print(f"robo_eyes.py self-test passed (gaze=({eyes._gx:.2f}, {eyes._gy:.2f})).")
