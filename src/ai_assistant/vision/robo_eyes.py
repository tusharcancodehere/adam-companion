# High-quality FluxGarage/Vector-inspired RoboEyes renderer with OLED bloom & smooth AA
import math
import random
import time
from typing import Literal

import cv2
import numpy as np

EyeMood = Literal["default", "happy", "tired", "angry", "curious", "thinking"]


def _draw_aa_rounded_rect(
    mask: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    r: int,
    val: int = 255,
) -> None:
    if w <= 0 or h <= 0:
        return
    r = max(0, min(r, w // 2, h // 2))
    # Draw at 2x resolution inside a tight ROI for razor-smooth anti-aliased edges
    pad = 4
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(mask.shape[1], x + w + pad)
    y1 = min(mask.shape[0], y + h + pad)
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:
        return

    hi = np.zeros((rh * 2, rw * 2), dtype=np.uint8)
    lx, ly, lw, lh, lr = (x - x0) * 2, (y - y0) * 2, w * 2, h * 2, r * 2
    cv2.rectangle(hi, (lx + lr, ly), (lx + lw - lr, ly + lh), val, -1)
    cv2.rectangle(hi, (lx, ly + lr), (lx + lw, ly + lh - lr), val, -1)
    for cx, cy in (
        (lx + lr, ly + lr),
        (lx + lw - lr, ly + lr),
        (lx + lr, ly + lh - lr),
        (lx + lw - lr, ly + lh - lr),
    ):
        cv2.circle(hi, (cx, cy), lr, val, -1)
    aa = cv2.resize(hi, (rw, rh), interpolation=cv2.INTER_AREA)
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], aa)


class RoboEyes:
    # Smoothly animated dual OLED robot eyes with bloom glow, parallax glint, and mood masks
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        eye_color: tuple[int, int, int] = (255, 225, 45),
        bg_color: tuple[int, int, int] = (6, 9, 15),
    ) -> None:
        self.width = width
        self.height = height
        self.eye_color = eye_color
        self.bg_color = bg_color
        self.mood: EyeMood = "default"
        self._target_gx = 0.0
        self._target_gy = 0.0
        self._gx = 0.0
        self._gy = 0.0
        self._openness = 1.0
        self._blink_phase = 0
        self._next_blink_at = time.monotonic() + random.uniform(2.5, 5.0)
        self._next_idle_at = time.monotonic() + 1.5
        self._idle_gx = 0.0
        self._idle_gy = 0.0
        self._bg_cache = self._build_vignette_bg()

    def _build_vignette_bg(self) -> np.ndarray:
        # Subtle radial studio vignette so the dark visor feels deep instead of flat black
        yy, xx = np.ogrid[: self.height, : self.width]
        nx = (xx - self.width * 0.5) / (self.width * 0.65)
        ny = (yy - self.height * 0.48) / (self.height * 0.65)
        falloff = np.clip(1.0 - (nx * nx + ny * ny) * 0.65, 0.25, 1.0).astype(np.float32)
        bg = np.zeros((self.height, self.width, 3), dtype=np.float32)
        for c in range(3):
            bg[:, :, c] = self.bg_color[c] * (0.6 + 0.8 * falloff)
        return bg

    def set_gaze(self, norm_x: float, norm_y: float) -> None:
        self._target_gx = max(-1.0, min(1.0, norm_x))
        self._target_gy = max(-1.0, min(1.0, norm_y))

    def set_mood(self, mood: EyeMood) -> None:
        self.mood = mood

    def trigger_blink(self) -> None:
        if self._blink_phase == 0:
            self._blink_phase = 1

    def step(self, dt: float = 1 / 30, idle: bool = False) -> None:
        now = time.monotonic()
        if self._blink_phase == 0 and now >= self._next_blink_at:
            self._blink_phase = 1
        if self._blink_phase == 1:
            self._openness = max(0.05, self._openness - dt * 12.0)
            if self._openness <= 0.06:
                self._blink_phase = 2
        elif self._blink_phase == 2:
            self._openness = min(1.0, self._openness + dt * 11.0)
            if self._openness >= 0.99:
                self._openness = 1.0
                self._blink_phase = 0
                self._next_blink_at = now + random.uniform(2.4, 5.2)

        if self.mood == "thinking":
            gx_goal = math.sin(now * 3.2) * 0.45
            gy_goal = -0.35 + math.cos(now * 2.1) * 0.12
        elif idle:
            if now >= self._next_idle_at:
                self._idle_gx = random.uniform(-0.55, 0.55)
                self._idle_gy = random.uniform(-0.22, 0.22)
                self._next_idle_at = now + random.uniform(1.4, 3.2)
            gx_goal, gy_goal = self._idle_gx, self._idle_gy
        else:
            gx_goal, gy_goal = self._target_gx, self._target_gy

        alpha = min(1.0, dt * 9.5)
        self._gx += (gx_goal - self._gx) * alpha
        self._gy += (gy_goal - self._gy) * alpha

    def render(self, status_text: str = "") -> np.ndarray:
        now = time.monotonic()
        # Sleek Vector/EMO proportions (wider squircle eyes)
        base_w = int(self.width * 0.165)
        base_h = int(self.height * 0.245)
        gap = int(self.width * 0.085)
        radius = int(min(base_w, base_h) * 0.34)
        max_shift_x = int(self.width * 0.15)
        max_shift_y = int(self.height * 0.11)

        cx = self.width // 2 + int(self._gx * max_shift_x)
        cy = int(self.height * 0.46) + int(self._gy * max_shift_y)

        pulse = 1.0 + (0.06 * math.sin(now * 6.0) if self.mood == "thinking" else 0.0)
        left_h = max(10, int(base_h * self._openness * pulse))
        right_h = max(
            10, int(base_h * self._openness * (1.08 if self.mood == "curious" else pulse))
        )

        lx = cx - gap // 2 - base_w
        rx = cx + gap // 2
        ly = cy - left_h // 2
        ry = cy - right_h // 2

        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        _draw_aa_rounded_rect(mask, lx, ly, base_w, left_h, radius)
        _draw_aa_rounded_rect(mask, rx, ry, base_w, right_h, radius)

        # Smooth anti-aliased eyelid masks
        if self.mood == "happy" and self._openness > 0.35:
            for ex, ey, eh in ((lx, ly, left_h), (rx, ry, right_h)):
                cv2.ellipse(
                    mask,
                    (ex + base_w // 2, ey + eh + int(eh * 0.12)),
                    (int(base_w * 0.62), int(eh * 0.56)),
                    0,
                    180,
                    360,
                    0,
                    -1,
                    cv2.LINE_AA,
                )
        elif self.mood == "tired":
            lid = int(base_h * 0.36)
            cv2.rectangle(mask, (lx - 4, ly - 4), (lx + base_w + 4, ly + lid), 0, -1)
            cv2.rectangle(mask, (rx - 4, ry - 4), (rx + base_w + 4, ry + lid), 0, -1)
        elif self.mood == "angry":
            pts_l = np.array(
                [
                    [lx - 4, ly - 4],
                    [lx + base_w + 4, ly - 4],
                    [lx + base_w + 4, ly + int(left_h * 0.38)],
                ]
            )
            pts_r = np.array(
                [[rx - 4, ry - 4], [rx + base_w + 4, ry - 4], [rx - 4, ry + int(right_h * 0.38)]]
            )
            cv2.fillPoly(mask, [pts_l, pts_r], 0, cv2.LINE_AA)

        # Subtle vertical sheen + soft specular glint for 3D eye depth
        alpha = mask.astype(np.float32) / 255.0
        # Soft OLED bloom halo (downsampled blur for high speed)
        small_mask = cv2.resize(
            alpha, (self.width // 4, self.height // 4), interpolation=cv2.INTER_AREA
        )
        glow_small = cv2.GaussianBlur(small_mask, (0, 0), sigmaX=7.5)
        glow = cv2.resize(glow_small, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        # Vertical gradient inside the eyes (brighter top, richer bottom)
        vgrad = np.linspace(1.12, 0.85, self.height, dtype=np.float32)[:, None]
        eye_rgb = np.zeros((self.height, self.width, 3), dtype=np.float32)
        for c in range(3):
            col = float(self.eye_color[c])
            eye_rgb[:, :, c] = col * vgrad

        canvas = (
            self._bg_cache + glow[:, :, None] * np.array(self.eye_color, dtype=np.float32) * 0.42
        )
        canvas = canvas * (1.0 - alpha[:, :, None]) + eye_rgb * alpha[:, :, None]

        # Subtle glossy highlight dot in upper-left of each eye (shifts slightly with gaze)
        if self._openness > 0.45 and self.mood != "happy":
            gx_off = int(self._gx * 8)
            gy_off = int(self._gy * 6)
            for ex, ey, eh in ((lx, ly, left_h), (rx, ry, right_h)):
                hx = ex + int(base_w * 0.28) + gx_off
                hy = ey + int(eh * 0.25) + gy_off
                cv2.circle(
                    canvas, (hx, hy), max(4, int(base_w * 0.06)), (255, 255, 255), -1, cv2.LINE_AA
                )

        out = np.clip(canvas, 0, 255).astype(np.uint8)

        # Animated 3-dot thinking indicator below the eyes while gathering API answer
        if self.mood == "thinking":
            for i in range(3):
                phase = (math.sin(now * 6.5 - i * 0.9) + 1.0) * 0.5
                dot_r = int(5 + phase * 6)
                dx = self.width // 2 + (i - 1) * 34
                dy = cy + base_h // 2 + 52
                col = tuple(int(c * (0.45 + 0.55 * phase)) for c in self.eye_color)
                cv2.circle(out, (dx, dy), dot_r, col, -1, cv2.LINE_AA)

        if status_text:
            (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.putText(
                out,
                status_text,
                ((self.width - tw) // 2, self.height - 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (145, 160, 180),
                1,
                cv2.LINE_AA,
            )
        return out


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
