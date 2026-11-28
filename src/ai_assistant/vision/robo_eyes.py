# High-speed, cute Vector/EMO-style RoboEyes renderer with ROI bloom & 2x AA
import math
import random
import time
from typing import Literal

import cv2
import numpy as np

EyeMood = Literal["default", "happy", "tired", "angry", "curious", "thinking"]


def _draw_aa_squircle(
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
    # Fast ROI-composited dual robot eyes with cute proportions, catchlights, and bloom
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
        self._next_blink_at = time.monotonic() + random.uniform(2.2, 4.8)
        self._next_idle_at = time.monotonic() + 1.5
        self._idle_gx = 0.0
        self._idle_gy = 0.0
        self._bg_u8 = self._build_vignette_bg()
        self._canvas = self._bg_u8.copy()
        self._prev_roi: tuple[int, int, int, int] | None = None
        self._eye_col_u16 = np.array(self.eye_color, dtype=np.uint16)

    def _build_vignette_bg(self) -> np.ndarray:
        yy, xx = np.ogrid[: self.height, : self.width]
        nx = (xx - self.width * 0.5) / (self.width * 0.65)
        ny = (yy - self.height * 0.48) / (self.height * 0.65)
        falloff = np.clip(1.0 - (nx * nx + ny * ny) * 0.65, 0.25, 1.0).astype(np.float32)
        bg = np.zeros((self.height, self.width, 3), dtype=np.float32)
        for c in range(3):
            bg[:, :, c] = self.bg_color[c] * (0.6 + 0.8 * falloff)
        return np.clip(bg, 0, 255).astype(np.uint8)

    def set_gaze(self, norm_x: float, norm_y: float) -> None:
        self._target_gx = max(-1.0, min(1.0, norm_x))
        self._target_gy = max(-1.0, min(1.0, norm_y))

    def set_mood(self, mood: EyeMood) -> None:
        self.mood = mood

    def trigger_blink(self) -> None:
        if self._blink_phase == 0:
            self._blink_phase = 1

    def step(self, dt: float = 1 / 60, idle: bool = False) -> None:
        dt = min(dt, 0.05)  # Clamp dt so a window drag never causes a jump
        now = time.monotonic()
        if self._blink_phase == 0 and now >= self._next_blink_at:
            self._blink_phase = 1
        if self._blink_phase == 1:
            # Snappy ~130 ms blink close+open
            self._openness = max(0.05, self._openness - dt * 16.0)
            if self._openness <= 0.06:
                self._blink_phase = 2
        elif self._blink_phase == 2:
            self._openness = min(1.0, self._openness + dt * 14.0)
            if self._openness >= 0.99:
                self._openness = 1.0
                self._blink_phase = 0
                self._next_blink_at = now + random.uniform(2.2, 4.8)

        if self.mood == "thinking":
            gx_goal = math.sin(now * 3.4) * 0.42
            gy_goal = -0.34 + math.cos(now * 2.2) * 0.10
        elif idle:
            if now >= self._next_idle_at:
                self._idle_gx = random.uniform(-0.5, 0.5)
                self._idle_gy = random.uniform(-0.2, 0.2)
                self._next_idle_at = now + random.uniform(1.3, 3.0)
            gx_goal, gy_goal = self._idle_gx, self._idle_gy
        else:
            gx_goal, gy_goal = self._target_gx, self._target_gy

        alpha = min(1.0, dt * 11.0)
        self._gx += (gx_goal - self._gx) * alpha
        self._gy += (gy_goal - self._gy) * alpha

    def render(self, status_text: str = "") -> np.ndarray:
        out = self._canvas
        # Restore only previous dirty ROI + bottom status strip instead of copying full 1080p frame
        if self._prev_roi is not None:
            px0, py0, px1, py1 = self._prev_roi
            out[py0:py1, px0:px1] = self._bg_u8[py0:py1, px0:px1]
        sb_y = max(0, self.height - 60)
        out[sb_y : self.height, :] = self._bg_u8[sb_y : self.height, :]
        now = time.monotonic()

        # Cute rounded squircle proportions
        base_w = int(self.width * 0.16)
        base_h = int(self.height * 0.25)
        gap = int(self.width * 0.075)
        radius = int(min(base_w, base_h) * 0.42)
        max_shift_x = int(self.width * 0.14)
        max_shift_y = int(self.height * 0.10)

        cx = self.width // 2 + int(self._gx * max_shift_x)
        cy = int(self.height * 0.46) + int(self._gy * max_shift_y)

        pulse = 1.0 + (0.06 * math.sin(now * 6.5) if self.mood == "thinking" else 0.0)
        left_h = max(10, int(base_h * self._openness * pulse))
        curious_boost = 1.10 if self.mood == "curious" else pulse
        right_h = max(10, int(base_h * self._openness * curious_boost))

        lx = cx - gap // 2 - base_w
        rx = cx + gap // 2
        ly = cy - left_h // 2
        ry = cy - right_h // 2

        # Tight ROI around both eyes (+ bloom margin) avoids full-screen float32 math
        pad = max(36, int(base_w * 0.22))
        x0 = max(0, lx - pad)
        y0 = max(0, min(ly, ry) - pad)
        x1 = min(self.width, rx + base_w + pad)
        y1 = min(self.height, max(ly + left_h, ry + right_h) + pad)
        rw, rh = x1 - x0, y1 - y0

        if rw > 8 and rh > 8:
            mask = np.zeros((rh, rw), dtype=np.uint8)
            rlx, rrx = lx - x0, rx - x0
            rly, rry = ly - y0, ry - y0
            _draw_aa_squircle(mask, rlx, rly, base_w, left_h, radius)
            _draw_aa_squircle(mask, rrx, rry, base_w, right_h, radius)

            if self.mood == "happy" and self._openness > 0.35:
                for ex, ey, eh in ((rlx, rly, left_h), (rrx, rry, right_h)):
                    cv2.ellipse(
                        mask,
                        (ex + base_w // 2, ey + eh + int(eh * 0.14)),
                        (int(base_w * 0.62), int(eh * 0.58)),
                        0,
                        180,
                        360,
                        0,
                        -1,
                        cv2.LINE_AA,
                    )
            elif self.mood == "tired":
                lid = int(base_h * 0.36)
                cv2.rectangle(mask, (rlx - 4, rly - 4), (rlx + base_w + 4, rly + lid), 0, -1)
                cv2.rectangle(mask, (rrx - 4, rry - 4), (rrx + base_w + 4, rry + lid), 0, -1)
            elif self.mood == "angry":
                pts_l = np.array(
                    [
                        [rlx - 4, rly - 4],
                        [rlx + base_w + 4, rly - 4],
                        [rlx + base_w + 4, rly + int(left_h * 0.38)],
                    ]
                )
                pts_r = np.array(
                    [
                        [rrx - 4, rry - 4],
                        [rrx + base_w + 4, rry - 4],
                        [rrx - 4, rry + int(right_h * 0.38)],
                    ]
                )
                cv2.fillPoly(mask, [pts_l, pts_r], 0, cv2.LINE_AA)

            sw, sh = max(4, rw // 6), max(4, rh // 6)
            glow_sm = cv2.GaussianBlur(
                cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST),
                (0, 0),
                sigmaX=4.0,
            )
            glow_u16 = cv2.resize(glow_sm, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(
                np.uint16
            )

            # Fast uint16 integer blending (no float32 allocations or np.clip)
            alpha_u16 = mask.astype(np.uint16)[:, :, None]
            inv_u16 = 255 - alpha_u16
            roi_u16 = out[y0:y1, x0:x1].astype(np.uint16)
            roi_u16 += (glow_u16[:, :, None] * self._eye_col_u16) >> 9
            np.minimum(roi_u16, 255, out=roi_u16)

            blended = ((roi_u16 * inv_u16 + self._eye_col_u16 * alpha_u16) >> 8).astype(np.uint8)

            # Subtle rosy cheek blush in happy mode
            if self.mood == "happy" and self._openness > 0.4:
                blush_r = (max(14, int(base_w * 0.16)), max(8, int(base_h * 0.08)))
                cv2.ellipse(
                    blended,
                    (rlx + int(base_w * 0.15), rly + left_h + 14),
                    blush_r,
                    0,
                    0,
                    360,
                    (130, 110, 235),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.ellipse(
                    blended,
                    (rrx + int(base_w * 0.85), rry + right_h + 14),
                    blush_r,
                    0,
                    0,
                    360,
                    (130, 110, 235),
                    -1,
                    cv2.LINE_AA,
                )

            # Dual specular catchlights for a cute, lively look
            if self._openness > 0.45 and self.mood != "happy":
                gx_off = int(self._gx * 8)
                gy_off = int(self._gy * 6)
                r_big = max(5, int(base_w * 0.075))
                r_tiny = max(2, int(base_w * 0.032))
                for ex, ey, eh in ((rlx, rly, left_h), (rrx, rry, right_h)):
                    hx = ex + int(base_w * 0.28) + gx_off
                    hy = ey + int(eh * 0.25) + gy_off
                    cv2.circle(blended, (hx, hy), r_big, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(
                        blended,
                        (hx + r_big * 2, hy + r_big * 2),
                        r_tiny,
                        (240, 252, 255),
                        -1,
                        cv2.LINE_AA,
                    )

            out[y0:y1, x0:x1] = blended
            self._prev_roi = (x0, y0, x1, y1)

        if self.mood == "thinking":
            dy = cy + base_h // 2 + 52
            for i in range(3):
                phase = (math.sin(now * 6.5 - i * 0.9) + 1.0) * 0.5
                dot_r = int(5 + phase * 6)
                dx = self.width // 2 + (i - 1) * 34
                col = tuple(int(c * (0.45 + 0.55 * phase)) for c in self.eye_color)
                cv2.circle(out, (dx, dy), dot_r, col, -1, cv2.LINE_AA)
            if self._prev_roi is not None:
                px0, py0, px1, py1 = self._prev_roi
                self._prev_roi = (px0, py0, px1, max(py1, min(self.height, dy + 16)))

        if status_text:
            (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.putText(
                out,
                status_text,
                ((self.width - tw) // 2, self.height - 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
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
        eyes.step(dt=0.016)
        frame = eyes.render(f"ADAM | {mood.upper()}")
        assert frame.shape == (720, 1280, 3)
        assert int(frame.sum()) > 0
    print(f"robo_eyes.py self-test passed (gaze=({eyes._gx:.2f}, {eyes._gy:.2f})).")
