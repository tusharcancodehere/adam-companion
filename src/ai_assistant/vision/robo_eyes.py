# High-speed, expressive RoboEyes renderer using 2x pre-bloom parametric masks and OpenCV
import math
import random
from dataclasses import dataclass, replace
from typing import Literal, get_args

import cv2
import numpy as np

EyeMood = Literal[
    "default",
    "happy",
    "tired",
    "angry",
    "curious",
    "thinking",
    "excited",
    "love",
    "sad",
    "surprised",
    "skeptical",
    "sleepy",
    "listening",
    "scanning",
]

EyeAnimation = Literal[
    "wink",
    "wink_left",
    "wink_right",
    "laugh",
    "nod",
    "shake",
    "startle",
    "double_blink",
]

_VALID_MOODS: tuple[str, ...] = get_args(EyeMood)
_VALID_ANIMATIONS: tuple[str, ...] = get_args(EyeAnimation)


@dataclass(slots=True)
class _SingleEyePose:
    w_scale: float = 1.0
    h_scale: float = 1.0
    y_off: float = 0.0
    top_lid: float = 0.0
    bot_lid: float = 0.0
    brow_tilt: float = 0.0
    happy_arch: float = 0.0
    shape_heart: float = 0.0
    catch_scale: float = 1.0


@dataclass(slots=True)
class _MoodPose:
    left: _SingleEyePose
    right: _SingleEyePose
    blush: float = 0.0
    glow_gain: float = 1.0
    star_catch: float = 0.0
    scan_fx: float = 0.0
    sleep_fx: float = 0.0
    think_fx: float = 0.0
    gaze_bias_x: float = 0.0
    gaze_bias_y: float = 0.0


def _sym(
    w_scale: float = 1.0,
    h_scale: float = 1.0,
    y_off: float = 0.0,
    top_lid: float = 0.0,
    bot_lid: float = 0.0,
    brow_tilt: float = 0.0,
    happy_arch: float = 0.0,
    shape_heart: float = 0.0,
    catch_scale: float = 1.0,
    **kwargs: float,
) -> _MoodPose:
    eye = _SingleEyePose(
        w_scale=w_scale,
        h_scale=h_scale,
        y_off=y_off,
        top_lid=top_lid,
        bot_lid=bot_lid,
        brow_tilt=brow_tilt,
        happy_arch=happy_arch,
        shape_heart=shape_heart,
        catch_scale=catch_scale,
    )
    return _MoodPose(left=replace(eye), right=replace(eye), **kwargs)


_MOOD_POSES: dict[str, _MoodPose] = {
    "default": _sym(),
    "happy": _sym(
        w_scale=1.08,
        h_scale=0.98,
        y_off=-0.04,
        happy_arch=0.92,
        catch_scale=0.30,
        blush=0.85,
        glow_gain=1.16,
    ),
    "tired": _sym(
        w_scale=1.02,
        h_scale=0.88,
        y_off=0.06,
        top_lid=0.44,
        brow_tilt=-0.16,
        catch_scale=0.65,
        glow_gain=0.78,
        gaze_bias_y=0.18,
    ),
    "angry": _sym(
        w_scale=1.04,
        h_scale=0.86,
        y_off=0.03,
        top_lid=0.22,
        brow_tilt=0.88,
        catch_scale=0.85,
        glow_gain=1.14,
    ),
    "curious": _MoodPose(
        left=_SingleEyePose(w_scale=0.96, h_scale=0.94, y_off=0.03, brow_tilt=-0.12),
        right=_SingleEyePose(w_scale=1.08, h_scale=1.15, y_off=-0.06, brow_tilt=0.18),
        blush=0.15,
        glow_gain=1.08,
    ),
    "thinking": _MoodPose(
        left=_SingleEyePose(w_scale=0.98, h_scale=0.88, top_lid=0.15, brow_tilt=0.10),
        right=_SingleEyePose(w_scale=1.02, h_scale=0.98, top_lid=0.04, brow_tilt=-0.12),
        glow_gain=1.04,
        think_fx=1.0,
    ),
    "excited": _sym(
        w_scale=1.12,
        h_scale=1.14,
        y_off=-0.05,
        catch_scale=1.15,
        blush=0.55,
        glow_gain=1.30,
        star_catch=1.0,
    ),
    "love": _sym(
        w_scale=1.10,
        h_scale=1.08,
        y_off=-0.03,
        shape_heart=1.0,
        catch_scale=0.80,
        blush=0.95,
        glow_gain=1.24,
    ),
    "sad": _sym(
        w_scale=0.96,
        h_scale=0.90,
        y_off=0.08,
        top_lid=0.26,
        brow_tilt=-0.85,
        catch_scale=1.28,
        glow_gain=0.82,
        gaze_bias_y=0.26,
    ),
    "surprised": _sym(
        w_scale=1.12,
        h_scale=1.24,
        y_off=-0.06,
        catch_scale=0.68,
        glow_gain=1.26,
    ),
    "skeptical": _MoodPose(
        left=_SingleEyePose(w_scale=1.00, h_scale=0.78, y_off=0.05, top_lid=0.48, brow_tilt=0.12),
        right=_SingleEyePose(w_scale=1.06, h_scale=1.08, y_off=-0.05, top_lid=0.0, brow_tilt=-0.26),
        glow_gain=0.98,
        gaze_bias_x=0.26,
    ),
    "sleepy": _sym(
        w_scale=1.04,
        h_scale=0.66,
        y_off=0.10,
        top_lid=0.58,
        bot_lid=0.18,
        happy_arch=0.22,
        catch_scale=0.18,
        glow_gain=0.68,
        sleep_fx=1.0,
    ),
    "listening": _sym(
        w_scale=1.05,
        h_scale=1.08,
        y_off=-0.02,
        catch_scale=1.10,
        glow_gain=1.14,
    ),
    "scanning": _sym(
        w_scale=1.06,
        h_scale=0.94,
        top_lid=0.08,
        bot_lid=0.08,
        catch_scale=0.72,
        glow_gain=1.12,
        scan_fx=1.0,
    ),
}

_ANIM_DEFAULTS: dict[str, float] = {
    "wink": 0.42,
    "wink_left": 0.42,
    "wink_right": 0.42,
    "laugh": 0.75,
    "nod": 0.55,
    "shake": 0.55,
    "startle": 0.48,
    "double_blink": 0.40,
}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_eye(cur: _SingleEyePose, tgt: _SingleEyePose, t: float) -> None:
    cur.w_scale = _lerp(cur.w_scale, tgt.w_scale, t)
    cur.h_scale = _lerp(cur.h_scale, tgt.h_scale, t)
    cur.y_off = _lerp(cur.y_off, tgt.y_off, t)
    cur.top_lid = _lerp(cur.top_lid, tgt.top_lid, t)
    cur.bot_lid = _lerp(cur.bot_lid, tgt.bot_lid, t)
    cur.brow_tilt = _lerp(cur.brow_tilt, tgt.brow_tilt, t)
    cur.happy_arch = _lerp(cur.happy_arch, tgt.happy_arch, t)
    cur.shape_heart = _lerp(cur.shape_heart, tgt.shape_heart, t)
    cur.catch_scale = _lerp(cur.catch_scale, tgt.catch_scale, t)


def _clone_pose(pose: _MoodPose) -> _MoodPose:
    return _MoodPose(
        left=replace(pose.left),
        right=replace(pose.right),
        blush=pose.blush,
        glow_gain=pose.glow_gain,
        star_catch=pose.star_catch,
        scan_fx=pose.scan_fx,
        sleep_fx=pose.sleep_fx,
        think_fx=pose.think_fx,
        gaze_bias_x=pose.gaze_bias_x,
        gaze_bias_y=pose.gaze_bias_y,
    )


def _build_heart_unit_pts(steps: int = 48) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, steps, endpoint=False, dtype=np.float32)
    x = 16.0 * (np.sin(t) ** 3)
    y = -(13.0 * np.cos(t) - 5.0 * np.cos(2.0 * t) - 2.0 * np.cos(3.0 * t) - np.cos(4.0 * t))
    x /= 16.0
    y = (y + 2.0) / 15.0
    return np.stack([x, y], axis=1)


_HEART_UNIT = _build_heart_unit_pts()


def _build_blush_sprite(bw: int, bh: int) -> np.ndarray:
    # Pre-render soft radial Gaussian cheek blush sprite (BGR float32)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    nx = (xx - (bw - 1) * 0.5) / max(1.0, bw * 0.5)
    ny = (yy - (bh - 1) * 0.5) / max(1.0, bh * 0.5)
    r2 = nx * nx + ny * ny
    falloff = np.exp(-3.4 * r2) * np.clip(1.0 - r2, 0.0, 1.0)
    col = np.array([135.0, 115.0, 245.0], dtype=np.float32)[None, None, :]
    return falloff[:, :, None] * col


class RoboEyes:
    # Real-time 2x-supersampled glowing RoboEyes engine for 60Hz-144Hz+ displays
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

        self._time = 0.0
        self._target_gx = 0.0
        self._target_gy = 0.0
        self._gx = 0.0
        self._gy = 0.0
        self._openness = 1.0
        self._blink_raw = 1.0
        self._blink_phase = 0
        self._next_blink_at = random.uniform(2.2, 4.8)
        self._next_idle_at = 1.5
        self._idle_gx = 0.0
        self._idle_gy = 0.0

        self._speaking_active = False
        self._speaking_level = 0.0
        self._speaking_env = 0.0
        self._listening_active = False
        self._listening_env = 0.0

        self._anim_name: EyeAnimation | None = None
        self._anim_elapsed = 0.0
        self._anim_duration = 0.0

        self._pose = _clone_pose(_MOOD_POSES["default"])
        self._target_pose = _clone_pose(_MOOD_POSES["default"])

        self._base_w = max(20, int(self.width * 0.16))
        self._base_h = max(16, int(self.height * 0.25))
        self._gap = max(10, int(self.width * 0.075))
        self._pad = max(12, int(self._base_w * 0.22))

        max_ew = int(self._base_w * 1.45)
        max_eh = int(self._base_h * 1.45)
        self._max_roi_w = max_ew + self._pad * 2 + 4
        self._max_roi_h = max_eh + self._pad * 2 + 4

        self._hi_buf = np.zeros((self._max_roi_h * 2, self._max_roi_w * 2), dtype=np.uint8)
        self._mask_buf = np.zeros((self._max_roi_h, self._max_roi_w), dtype=np.uint8)
        self._glow_q_buf = np.zeros(
            (max(8, self._max_roi_h // 4), max(8, self._max_roi_w // 4)), dtype=np.uint8
        )
        self._glow_q_blur = np.zeros_like(self._glow_q_buf)
        self._glow_1x_buf = np.zeros((self._max_roi_h, self._max_roi_w), dtype=np.uint8)

        self._eye_col_f32 = np.array(self.eye_color, dtype=np.float32)[None, None, :]
        # Pre-baked vertical gradient fill template for zero-cost eye interior shading
        v_ramp = np.linspace(1.14, 0.86, self._max_roi_h, dtype=np.float32)[:, None, None]
        fill_col = np.clip(self._eye_col_f32 * v_ramp, 0.0, 255.0).astype(np.uint8)
        self._fill_template = np.broadcast_to(
            fill_col, (self._max_roi_h, self._max_roi_w, 3)
        ).copy()

        # Reusable ROI scratch buffers (zero per-frame allocations)
        self._g3_buf = np.empty((self._max_roi_h, self._max_roi_w, 3), dtype=np.uint8)
        self._roi_u8 = np.empty((self._max_roi_h, self._max_roi_w, 3), dtype=np.uint8)
        self._scan_f3_buf = np.empty((self._max_roi_h, self._max_roi_w, 3), dtype=np.uint8)
        self._m_f32 = np.empty((self._max_roi_h, self._max_roi_w), dtype=np.float32)
        self._inv_m_f32 = np.empty((self._max_roi_h, self._max_roi_w), dtype=np.float32)
        self._lut_base = np.arange(256, dtype=np.float32)[:, None] * (0.44 / 255.0)
        self._glow_lut = np.zeros((1, 256, 3), dtype=np.uint8)

        self._blush_w = max(20, int(self._base_w * 0.44))
        self._blush_h = max(12, int(self._base_h * 0.24))
        self._blush_sprite = _build_blush_sprite(self._blush_w, self._blush_h)
        self._blush_u8_buf = np.empty((self._blush_h, self._blush_w, 3), dtype=np.uint8)

        self._bg_u8 = np.full((self.height, self.width, 3), self.bg_color, dtype=np.uint8)
        self._canvas = self._bg_u8.copy()

    def set_gaze(self, norm_x: float, norm_y: float) -> None:
        self._target_gx = max(-1.0, min(1.0, float(norm_x)))
        self._target_gy = max(-1.0, min(1.0, float(norm_y)))

    def set_mood(self, mood: EyeMood) -> None:
        resolved = mood if mood in _VALID_MOODS else "default"
        self.mood = resolved  # type: ignore[assignment]
        self._target_pose = _clone_pose(_MOOD_POSES[resolved])

    def set_speaking(self, active: bool, level: float = 0.0) -> None:
        self._speaking_active = bool(active)
        self._speaking_level = max(0.0, min(1.0, float(level))) if active else 0.0

    def set_listening(self, active: bool) -> None:
        self._listening_active = bool(active)

    def trigger_blink(self) -> None:
        if self._blink_phase == 0:
            self._blink_phase = 1

    def play_animation(self, name: EyeAnimation, duration: float | None = None) -> None:
        if name not in _VALID_ANIMATIONS:
            return
        self._anim_name = name
        self._anim_elapsed = 0.0
        base_dur = _ANIM_DEFAULTS[name]
        self._anim_duration = max(0.08, float(duration)) if duration is not None else base_dur

    def step(self, dt: float = 1 / 60, idle: bool = False) -> None:
        dt = max(0.001, min(float(dt), 0.05))
        self._time += dt
        now = self._time

        # Ease-in/out blink progression
        if self._blink_phase == 0 and now >= self._next_blink_at:
            self._blink_phase = 1
        if self._blink_phase == 1:
            self._blink_raw = max(0.0, self._blink_raw - dt * 13.5)
            if self._blink_raw <= 0.001:
                self._blink_raw = 0.0
                self._blink_phase = 2
        elif self._blink_phase == 2:
            self._blink_raw = min(1.0, self._blink_raw + dt * 9.5)
            if self._blink_raw >= 0.999:
                self._blink_raw = 1.0
                self._blink_phase = 0
                self._next_blink_at = now + random.uniform(2.2, 4.8)

        s = self._blink_raw
        eased = s * s * (3.0 - 2.0 * s)
        self._openness = 0.04 + 0.96 * eased

        # Smooth pose tweening
        pose_alpha = min(1.0, dt * 12.0)
        _lerp_eye(self._pose.left, self._target_pose.left, pose_alpha)
        _lerp_eye(self._pose.right, self._target_pose.right, pose_alpha)
        self._pose.blush = _lerp(self._pose.blush, self._target_pose.blush, pose_alpha)
        self._pose.glow_gain = _lerp(self._pose.glow_gain, self._target_pose.glow_gain, pose_alpha)
        self._pose.star_catch = _lerp(
            self._pose.star_catch, self._target_pose.star_catch, pose_alpha
        )
        self._pose.scan_fx = _lerp(self._pose.scan_fx, self._target_pose.scan_fx, pose_alpha)
        self._pose.sleep_fx = _lerp(self._pose.sleep_fx, self._target_pose.sleep_fx, pose_alpha)
        self._pose.think_fx = _lerp(self._pose.think_fx, self._target_pose.think_fx, pose_alpha)
        self._pose.gaze_bias_x = _lerp(
            self._pose.gaze_bias_x, self._target_pose.gaze_bias_x, pose_alpha
        )
        self._pose.gaze_bias_y = _lerp(
            self._pose.gaze_bias_y, self._target_pose.gaze_bias_y, pose_alpha
        )

        # Activity envelope smoothing
        spk_target = 1.0 if self._speaking_active else 0.0
        self._speaking_env = _lerp(self._speaking_env, spk_target, min(1.0, dt * 14.0))
        lst_target = 1.0 if (self._listening_active or self.mood == "listening") else 0.0
        self._listening_env = _lerp(self._listening_env, lst_target, min(1.0, dt * 10.0))

        # One-shot animation timer
        if self._anim_name is not None:
            self._anim_elapsed += dt
            if self._anim_elapsed >= self._anim_duration:
                self._anim_name = None
                self._anim_elapsed = 0.0

        # Gaze goals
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

        gaze_alpha = min(1.0, dt * 11.0)
        self._gx += (gx_goal - self._gx) * gaze_alpha
        self._gy += (gy_goal - self._gy) * gaze_alpha

    def _compute_anim_offsets(self) -> tuple[float, float, float, float, float, float, float]:
        # Returns (dx_norm, dy_norm, l_wink, r_wink, laugh_amt, startle_amt, blink_mul)
        if self._anim_name is None or self._anim_duration <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

        u = max(0.0, min(1.0, self._anim_elapsed / self._anim_duration))
        env = math.sin(math.pi * u)

        if self._anim_name in ("wink", "wink_right"):
            return 0.0, -0.02 * env, 0.0, env, 0.0, 0.0, 1.0
        if self._anim_name == "wink_left":
            return 0.0, -0.02 * env, env, 0.0, 0.0, 0.0, 1.0
        if self._anim_name == "laugh":
            bounce = math.sin(u * math.pi * 5.0) * 0.07 * env
            return 0.0, bounce - 0.04 * env, 0.0, 0.0, env, 0.0, 1.0
        if self._anim_name == "nod":
            nod_y = 0.22 * abs(math.sin(u * math.pi * 2.0)) * (1.0 - 0.25 * u)
            return 0.0, nod_y, 0.0, 0.0, 0.0, 0.0, 1.0
        if self._anim_name == "shake":
            shake_x = math.sin(u * math.pi * 5.0) * 0.16 * (1.0 - 0.35 * u)
            return shake_x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
        if self._anim_name == "startle":
            pop = math.sin(math.pi * min(1.0, u * 1.4)) * (1.0 - 0.4 * u)
            return 0.0, -0.08 * pop, 0.0, 0.0, 0.0, pop, 1.0
        if self._anim_name == "double_blink":
            dip1 = math.exp(-(((u - 0.25) / 0.10) ** 2))
            dip2 = math.exp(-(((u - 0.72) / 0.10) ** 2))
            blink_mul = max(0.05, 1.0 - 0.94 * max(dip1, dip2))
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, blink_mul
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

    def _render_eye(
        self,
        out: np.ndarray,
        cx: int,
        cy: int,
        ew: int,
        eh: int,
        is_left: bool,
        top_lid: float,
        bot_lid: float,
        brow_tilt: float,
        happy_arch: float,
        shape_heart: float,
        glow_gain: float,
        catch_scale: float,
        star_catch: float,
        scan_fx: float,
        eff_gx: float,
        eff_gy: float,
        openness: float,
    ) -> None:
        pad = self._pad
        roi_w = min(self._max_roi_w, ew + pad * 2)
        roi_h = min(self._max_roi_h, eh + pad * 2)

        x0 = cx - roi_w // 2
        y0 = cy - roi_h // 2
        x1 = x0 + roi_w
        y1 = y0 + roi_h

        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(self.width, x1), min(self.height, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return

        # 2x supersampled parametric mask before Gaussian bloom
        hi_w, hi_h = roi_w * 2, roi_h * 2
        hi = self._hi_buf[:hi_h, :hi_w]
        hi.fill(0)

        ew2 = max(8, ew * 2)
        eh2 = max(6, eh * 2)
        rcx, rcy = roi_w, roi_h
        lx2 = rcx - ew2 // 2
        ly2 = rcy - eh2 // 2
        rx2 = lx2 + ew2
        ry2 = ly2 + eh2

        if shape_heart >= 0.5:
            pts = _HEART_UNIT.copy()
            pts[:, 0] = rcx + pts[:, 0] * (ew2 * 0.50)
            pts[:, 1] = rcy + pts[:, 1] * (eh2 * 0.50)
            cv2.fillPoly(hi, [np.round(pts).astype(np.int32)], 255)
        else:
            r2 = max(2, min(int(min(ew2, eh2) * 0.44), ew2 // 2, eh2 // 2))
            cv2.rectangle(hi, (lx2 + r2, ly2), (rx2 - r2, ry2), 255, -1)
            cv2.rectangle(hi, (lx2, ly2 + r2), (rx2, ry2 - r2), 255, -1)
            for corner in (
                (lx2 + r2, ly2 + r2),
                (rx2 - r2, ly2 + r2),
                (lx2 + r2, ry2 - r2),
                (rx2 - r2, ry2 - r2),
            ):
                cv2.circle(hi, corner, r2, 255, -1)

        # Curved crescent subtraction on 2x mask (no harsh post-bloom cutout!)
        if happy_arch > 0.02:
            arch_cy = rcy + int(eh2 * (0.58 - 0.14 * happy_arch))
            arch_rx = max(4, int(ew2 * 0.56))
            arch_ry = max(3, int(eh2 * (0.08 + 0.50 * happy_arch)))
            cv2.ellipse(hi, (rcx, arch_cy), (arch_rx, arch_ry), 0, 0, 360, 0, -1)

        # Smooth curved top-eyelid & brow-tilt subtraction on 2x mask
        if top_lid > 0.01 or abs(brow_tilt) > 0.03:
            base_lid_y = ly2 + eh2 * max(0.0, top_lid)
            tilt_shift = brow_tilt * eh2 * 0.24
            if is_left:
                y_left = base_lid_y - tilt_shift * 0.55
                y_right = base_lid_y + tilt_shift * 0.95
            else:
                y_left = base_lid_y + tilt_shift * 0.95
                y_right = base_lid_y - tilt_shift * 0.55
            y_mid = (y_left + y_right) * 0.5 - eh2 * (0.04 if brow_tilt <= 0 else -0.01)
            poly = np.array(
                [
                    [lx2 - 12, 0],
                    [rx2 + 12, 0],
                    [rx2 + 12, int(y_right)],
                    [rcx, int(y_mid)],
                    [lx2 - 12, int(y_left)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(hi, [poly], 0)

        # Smooth bottom eyelid subtraction on 2x mask
        if bot_lid > 0.01:
            bot_y = int(ry2 - eh2 * bot_lid)
            poly_b = np.array(
                [
                    [lx2 - 12, bot_y + int(eh2 * 0.03)],
                    [rcx, bot_y - int(eh2 * 0.03)],
                    [rx2 + 12, bot_y + int(eh2 * 0.03)],
                    [rx2 + 12, hi_h],
                    [lx2 - 12, hi_h],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(hi, [poly_b], 0)

        mask = self._mask_buf[:roi_h, :roi_w]
        cv2.resize(hi, (roi_w, roi_h), dst=mask, interpolation=cv2.INTER_AREA)

        # 1/4-resolution Gaussian bloom around the exact shaped silhouette
        qw = max(8, roi_w // 4)
        qh = max(8, roi_h // 4)
        gq = self._glow_q_buf[:qh, :qw]
        gqb = self._glow_q_blur[:qh, :qw]
        glow_1x = self._glow_1x_buf[:roi_h, :roi_w]

        cv2.resize(mask, (qw, qh), dst=gq, interpolation=cv2.INTER_AREA)
        sigma_q = max(1.6, (ew * 0.085) * 0.25)
        cv2.GaussianBlur(gq, (0, 0), sigmaX=sigma_q, dst=gqb)
        cv2.resize(gqb, (roi_w, roi_h), dst=glow_1x, interpolation=cv2.INTER_LINEAR)

        # Clipped canvas coordinates inside ROI
        sx0, sy0 = cx0 - x0, cy0 - y0
        sx1, sy1 = cx1 - x0, cy1 - y0
        cw, ch = sx1 - sx0, sy1 - sy0

        mask_sub = mask[sy0:sy1, sx0:sx1]
        glow_sub = glow_1x[sy0:sy1, sx0:sx1]

        roi_u8 = self._roi_u8[:ch, :cw]
        g3_u8 = self._g3_buf[:ch, :cw]
        np.copyto(roi_u8, out[cy0:cy1, cx0:cx1])

        # Fast SIMD additive bloom via 256-entry BGR LUT
        cv2.cvtColor(glow_sub, cv2.COLOR_GRAY2BGR, dst=g3_u8)
        cv2.LUT(g3_u8, self._glow_lut, dst=g3_u8)
        cv2.add(roi_u8, g3_u8, dst=roi_u8)

        # Fast SIMD alpha composite with pre-baked vertical eye gradient
        f3_u8 = self._fill_template[sy0:sy1, sx0:sx1]
        if scan_fx > 0.05:
            scan_buf = self._scan_f3_buf[:ch, :cw]
            np.copyto(scan_buf, f3_u8)
            scan_u = (math.sin(self._time * 3.8) + 1.0) * 0.5
            scan_x = int((cx - x0 - ew * 0.5) - sx0 + ew * scan_u)
            band = max(2, ew // 14)
            bx0 = max(0, scan_x - band)
            bx1 = min(cw, scan_x + band + 1)
            if bx1 > bx0:
                beam_val = int(110 * scan_fx)
                cv2.add(
                    scan_buf[:, bx0:bx1],
                    (beam_val, beam_val, beam_val, 0),
                    dst=scan_buf[:, bx0:bx1],
                )
            f3_u8 = scan_buf

        m_f = self._m_f32[:ch, :cw]
        inv_m_f = self._inv_m_f32[:ch, :cw]
        np.multiply(mask_sub, 1.0 / 255.0, out=m_f, casting="unsafe")
        np.subtract(1.0, m_f, out=inv_m_f)
        cv2.blendLinear(f3_u8, roi_u8, m_f, inv_m_f, dst=roi_u8)
        np.copyto(out[cy0:cy1, cx0:cx1], roi_u8)

        # Specular catchlights & star sparkles
        if openness > 0.42 and catch_scale > 0.15 and happy_arch < 0.65:
            gx_off = int(eff_gx * max(2.0, ew * 0.05))
            gy_off = int(eff_gy * max(2.0, eh * 0.04))
            vis_top = int(eh * top_lid * 0.5)
            hx = cx - int(ew * 0.22) + gx_off
            hy = cy - int(eh * 0.24) + vis_top + gy_off
            r_big = max(2, int(ew * 0.075 * min(1.2, catch_scale)))
            r_tiny = max(1, int(ew * 0.032 * min(1.2, catch_scale)))

            if star_catch > 0.35:
                arm = max(4, int(ew * 0.16 * (0.85 + 0.2 * math.sin(self._time * 10.0))))
                thick = max(1, r_tiny)
                cv2.line(out, (hx - arm, hy), (hx + arm, hy), (255, 255, 255), thick, cv2.LINE_AA)
                cv2.line(out, (hx, hy - arm), (hx, hy + arm), (255, 255, 255), thick, cv2.LINE_AA)
                cv2.circle(out, (hx, hy), max(2, r_big // 2 + 1), (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(out, (hx, hy), r_big, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(
                    out,
                    (hx + r_big * 2, hy + r_big * 2),
                    r_tiny,
                    (240, 252, 255),
                    -1,
                    cv2.LINE_AA,
                )

    def _draw_blush(self, out: np.ndarray, cx: int, cy: int, intensity: float) -> None:
        if intensity <= 0.02:
            return
        x0 = cx - self._blush_w // 2
        y0 = cy - self._blush_h // 2
        x1 = x0 + self._blush_w
        y1 = y0 + self._blush_h

        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(self.width, x1), min(self.height, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return

        patch = self._blush_sprite[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        bw, bh = cx1 - cx0, cy1 - cy0
        blush_u8 = self._blush_u8_buf[:bh, :bw]
        np.multiply(patch, intensity, out=blush_u8, casting="unsafe")
        cv2.add(out[cy0:cy1, cx0:cx1], blush_u8, dst=out[cy0:cy1, cx0:cx1])

    def _draw_speaking_equalizer(self, out: np.ndarray, cx: int, cy: int, env: float) -> None:
        if env <= 0.02:
            return
        num_bars = 9
        spacing = max(6, int(self.width * 0.017))
        bar_thick = max(2, int(self.width * 0.0055))
        glow_thick = bar_thick + max(3, bar_thick)
        max_amp = max(6, int(self.height * 0.038))
        base_amp = max(2, int(self.height * 0.008))
        lvl_boost = 0.72 + 0.48 * self._speaking_level

        glow_col = tuple(int(c * (0.36 * env)) for c in self.eye_color)
        core_col = tuple(min(255, int(c * (0.75 + 0.25 * env))) for c in self.eye_color)
        hi_col = tuple(min(255, int(c * 0.65 + 90)) for c in core_col)

        mid = (num_bars - 1) * 0.5
        for i in range(num_bars):
            dist_weight = 1.0 - 0.55 * (abs(i - mid) / max(1.0, mid))
            wave = 0.55 * abs(math.sin(self._time * 11.5 + i * 0.85)) + 0.45 * abs(
                math.cos(self._time * 7.3 - i * 1.15)
            )
            amp = int((base_amp + max_amp * wave * dist_weight * lvl_boost) * env)
            bx = cx + int((i - mid) * spacing)
            p1 = (bx, max(0, cy - amp))
            p2 = (bx, min(self.height - 1, cy + amp))
            cv2.line(out, p1, p2, glow_col, glow_thick, cv2.LINE_AA)
            cv2.line(out, p1, p2, core_col, bar_thick, cv2.LINE_AA)
            inner = max(1, amp // 2)
            cv2.line(
                out,
                (bx, max(0, cy - inner)),
                (bx, min(self.height - 1, cy + inner)),
                hi_col,
                max(1, bar_thick // 2),
                cv2.LINE_AA,
            )

    def _draw_listening_pulse(self, out: np.ndarray, cx: int, cy: int, env: float) -> None:
        if env <= 0.02:
            return
        pulse = (math.sin(self._time * 4.2) + 1.0) * 0.5
        radius_x = max(12, int(self._base_w * (0.28 + 0.08 * pulse)))
        radius_y = max(4, int(self._base_h * (0.055 + 0.02 * pulse)))
        col = tuple(int(c * (0.35 + 0.35 * pulse) * env) for c in self.eye_color)
        thick = max(1, int(self.width * 0.0022))
        cv2.ellipse(out, (cx, cy), (radius_x, radius_y), 0, 15, 165, col, thick, cv2.LINE_AA)
        dot_r = max(2, int(self.width * 0.004))
        cv2.circle(out, (cx, cy), dot_r, col, -1, cv2.LINE_AA)

    def _draw_thinking_dots(self, out: np.ndarray, cx: int, cy: int, fx: float) -> None:
        if fx <= 0.04:
            return
        step_x = max(10, int(self.width * 0.027))
        min_r = max(2, int(self.height * 0.006))
        max_r = max(4, int(self.height * 0.014))
        for i in range(3):
            phase = (math.sin(self._time * 6.5 - i * 0.9) + 1.0) * 0.5
            dot_r = int(min_r + phase * (max_r - min_r))
            dx = cx + (i - 1) * step_x
            col = tuple(int(c * (0.40 + 0.60 * phase) * fx) for c in self.eye_color)
            cv2.circle(out, (dx, cy), dot_r, col, -1, cv2.LINE_AA)

    def _draw_sleepy_zs(self, out: np.ndarray, rx: int, ry: int, fx: float) -> None:
        if fx <= 0.05:
            return
        base_scale = max(0.32, self.height / 1050.0)
        drift_h = max(18, int(self._base_h * 0.72))
        for i in range(3):
            u = (self._time * 0.42 + i * 0.33) % 1.0
            zx = rx + int(self._base_w * 0.25 + u * self._base_w * 0.28)
            zy = ry - int(self._base_h * 0.35 + u * drift_h)
            fade = math.sin(math.pi * u) * fx
            col = tuple(int(c * 0.85 * fade) for c in self.eye_color)
            if 0 <= zx < self.width - 8 and 8 <= zy < self.height:
                cv2.putText(
                    out,
                    "Z",
                    (zx, zy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    base_scale * (0.65 + 0.45 * u),
                    col,
                    max(1, int(base_scale * 2.2)),
                    cv2.LINE_AA,
                )

    def render(self, status_text: str = "") -> np.ndarray:
        out = self._canvas
        np.copyto(out, self._bg_u8)

        # Update 256-entry bloom LUT for current glow_gain
        lut_f = self._lut_base * (self._pose.glow_gain * self._eye_col_f32[0])
        np.clip(lut_f, 0.0, 255.0, out=lut_f)
        self._glow_lut[0] = lut_f.astype(np.uint8)

        dx_anim, dy_anim, l_wink, r_wink, laugh_amt, startle_amt, blink_mul = (
            self._compute_anim_offsets()
        )

        # Subtle idle breathing & mood micro-motion
        breath = 1.0 + 0.015 * math.sin(self._time * 2.4)
        think_pulse = 1.0 + (0.04 * math.sin(self._time * 6.5) if self.mood == "thinking" else 0.0)
        love_pulse = 1.0 + 0.06 * math.sin(self._time * 5.2) * self._pose.left.shape_heart

        eff_gx = max(-1.0, min(1.0, self._gx + self._pose.gaze_bias_x + dx_anim * 1.4))
        eff_gy = max(-1.0, min(1.0, self._gy + self._pose.gaze_bias_y + dy_anim * 1.1))
        eff_open = max(0.04, self._openness * blink_mul)

        max_shift_x = int(self.width * 0.13)
        max_shift_y = int(self.height * 0.095)
        cx = self.width // 2 + int(eff_gx * max_shift_x)
        cy = int(self.height * 0.45) + int(eff_gy * max_shift_y)

        squash_w = 1.0 + 0.16 * (1.0 - eff_open)
        startle_w = 1.0 + 0.14 * startle_amt
        startle_h = 1.0 + 0.24 * startle_amt

        l_pose = self._pose.left
        r_pose = self._pose.right

        l_ew = max(12, int(self._base_w * l_pose.w_scale * squash_w * startle_w * love_pulse))
        r_ew = max(12, int(self._base_w * r_pose.w_scale * squash_w * startle_w * love_pulse))
        l_eh = max(
            6,
            int(
                self._base_h
                * l_pose.h_scale
                * eff_open
                * breath
                * think_pulse
                * startle_h
                * love_pulse
                * (1.0 - 0.18 * l_wink)
            ),
        )
        r_eh = max(
            6,
            int(
                self._base_h
                * r_pose.h_scale
                * eff_open
                * breath
                * think_pulse
                * startle_h
                * love_pulse
                * (1.0 - 0.18 * r_wink)
            ),
        )

        half_span = self._gap // 2 + self._base_w // 2
        lx = cx - half_span
        rx = cx + half_span
        ly = cy + int(self._base_h * l_pose.y_off) - int(self._base_h * 0.05 * l_wink)
        ry = cy + int(self._base_h * r_pose.y_off) - int(self._base_h * 0.05 * r_wink)

        l_arch = max(l_pose.happy_arch, l_wink * 0.94, laugh_amt * 0.94)
        r_arch = max(r_pose.happy_arch, r_wink * 0.94, laugh_amt * 0.94)

        self._render_eye(
            out=out,
            cx=lx,
            cy=ly,
            ew=l_ew,
            eh=l_eh,
            is_left=True,
            top_lid=max(l_pose.top_lid, l_wink * 0.28),
            bot_lid=l_pose.bot_lid,
            brow_tilt=l_pose.brow_tilt,
            happy_arch=l_arch,
            shape_heart=l_pose.shape_heart,
            glow_gain=self._pose.glow_gain,
            catch_scale=l_pose.catch_scale,
            star_catch=self._pose.star_catch,
            scan_fx=self._pose.scan_fx,
            eff_gx=eff_gx,
            eff_gy=eff_gy,
            openness=eff_open,
        )
        self._render_eye(
            out=out,
            cx=rx,
            cy=ry,
            ew=r_ew,
            eh=r_eh,
            is_left=False,
            top_lid=max(r_pose.top_lid, r_wink * 0.28),
            bot_lid=r_pose.bot_lid,
            brow_tilt=r_pose.brow_tilt,
            happy_arch=r_arch,
            shape_heart=r_pose.shape_heart,
            glow_gain=self._pose.glow_gain,
            catch_scale=r_pose.catch_scale,
            star_catch=self._pose.star_catch,
            scan_fx=self._pose.scan_fx,
            eff_gx=eff_gx,
            eff_gy=eff_gy,
            openness=eff_open,
        )

        # Soft radial cheek blush
        blush_amt = min(1.0, max(self._pose.blush, laugh_amt * 0.95, max(l_wink, r_wink) * 0.45))
        if blush_amt > 0.02:
            cheek_y_l = ly + int(self._base_h * 0.62)
            cheek_y_r = ry + int(self._base_h * 0.62)
            self._draw_blush(out, lx - int(self._base_w * 0.30), cheek_y_l, blush_amt)
            self._draw_blush(out, rx + int(self._base_w * 0.30), cheek_y_r, blush_amt)

        # Sleepy Z particles
        if self._pose.sleep_fx > 0.05:
            self._draw_sleepy_zs(out, rx, ry, self._pose.sleep_fx)

        # Decoupled lower-face activity overlays (speaking, thinking, listening)
        overlay_y = min(
            self.height - max(24, int(self.height * 0.09)),
            cy + int(self._base_h * 0.84),
        )
        if self._speaking_env > 0.02:
            self._draw_speaking_equalizer(out, self.width // 2, overlay_y, self._speaking_env)
        elif self._pose.think_fx > 0.05:
            self._draw_thinking_dots(out, self.width // 2, overlay_y, self._pose.think_fx)
        elif self._listening_env > 0.02:
            self._draw_listening_pulse(out, self.width // 2, overlay_y, self._listening_env)

        if status_text:
            font_scale = max(0.32, min(1.0, self.height / 1200.0))
            thick = 1 if self.height < 900 else 2
            (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            tx = max(8, (self.width - tw) // 2)
            ty = max(14, self.height - max(12, int(self.height * 0.036)))
            cv2.putText(
                out,
                status_text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (145, 160, 180),
                thick,
                cv2.LINE_AA,
            )
        return out


if __name__ == "__main__":
    eyes = RoboEyes()
    eyes.set_gaze(0.8, -0.3)
    for mood in _VALID_MOODS:
        eyes.set_mood(mood)  # type: ignore[arg-type]
        eyes.step(dt=0.016)
        frame = eyes.render(f"ADAM | {mood.upper()}")
        assert frame.shape == (720, 1280, 3)
        assert int(frame.sum()) > 0
    eyes.set_speaking(True, level=0.7)
    eyes.play_animation("wink")
    eyes.step(dt=0.05)
    f_anim = eyes.render("ADAM | WINK")
    assert f_anim.shape == (720, 1280, 3) and int(f_anim.sum()) > 0
    print(f"robo_eyes.py self-test passed (gaze=({eyes._gx:.2f}, {eyes._gy:.2f})).")
