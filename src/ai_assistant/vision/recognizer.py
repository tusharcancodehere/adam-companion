# Local human face recognition with first-seen target lock, cosine matching, EMA, and hysteresis
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

from ai_assistant.device import HardwareProfile

RecognitionStatus = Literal["locked", "verifying", "unknown", "no_face"]


@dataclass(slots=True)
class RecognitionResult:
    status: RecognitionStatus
    user_id: int | None
    name: str
    confidence: float  # 0.0 to 100.0
    bbox: tuple[int, int, int, int] | None = None


def select_primary_face(faces: list[Any], last_center: tuple[float, float] | None) -> Any | None:
    # Lock onto first-seen face, then track nearest center to prevent gaze hijacking
    if not faces:
        return None
    if last_center is None:
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    lx, ly = last_center

    def _dist_sq(f: Any) -> float:
        cx = (f.bbox[0] + f.bbox[2]) * 0.5
        cy = (f.bbox[1] + f.bbox[3]) * 0.5
        return (cx - lx) ** 2 + (cy - ly) ** 2

    return min(faces, key=_dist_sq)


class FaceMatcher:
    # Deterministic matcher over enrolled embeddings with temporal smoothing
    def __init__(
        self,
        enrolled: list[tuple[int, str, np.ndarray]],
        similarity_threshold: float = 0.55,
        margin_threshold: float = 0.08,
        lock_frames: int = 5,
        unlock_frames: int = 15,
        ema_alpha: float = 0.35,
    ) -> None:
        self._enrolled = enrolled
        self._similarity_threshold = similarity_threshold
        self._margin_threshold = margin_threshold
        self._lock_frames = lock_frames
        self._unlock_frames = unlock_frames
        self._ema_alpha = ema_alpha
        self._locked_user: tuple[int, str] | None = None
        self._candidate_user_id: int | None = None
        self._candidate_streak = 0
        self._missed_streak = 0
        self._mismatch_streak = 0
        self._smoothed_confidence = 0.0

    def update_enrolled(self, enrolled: list[tuple[int, str, np.ndarray]]) -> None:
        self._enrolled = enrolled

    def _score_embedding(self, embedding: np.ndarray) -> tuple[int | None, str, float]:
        if not self._enrolled:
            return None, "UNKNOWN", 0.0
        vec = np.asarray(embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            return None, "UNKNOWN", 0.0
        vec = vec / norm

        best_per_user: dict[int, tuple[str, float]] = {}
        for uid, name, ref in self._enrolled:
            sim = float(np.dot(vec, ref))
            prev = best_per_user.get(uid)
            if prev is None or sim > prev[1]:
                best_per_user[uid] = (name, sim)

        ranked = sorted(best_per_user.items(), key=lambda item: item[1][1], reverse=True)
        best_uid, (best_name, best_sim) = ranked[0]
        second_sim = ranked[1][1][1] if len(ranked) > 1 else -1.0

        if best_sim < self._similarity_threshold:
            return None, "UNKNOWN", max(0.0, best_sim)
        if (best_sim - second_sim) < self._margin_threshold:
            return None, "UNKNOWN", max(0.0, best_sim)
        return best_uid, best_name, best_sim

    def step(
        self, embedding: np.ndarray | None, bbox: tuple[int, int, int, int] | None = None
    ) -> RecognitionResult:
        if embedding is None:
            self._missed_streak += 1
            self._smoothed_confidence *= 1.0 - self._ema_alpha
            if self._locked_user is not None and self._missed_streak < self._unlock_frames:
                uid, name = self._locked_user
                return RecognitionResult(
                    status="locked",
                    user_id=uid,
                    name=name,
                    confidence=self._smoothed_confidence,
                    bbox=None,
                )
            self._locked_user = None
            self._candidate_user_id = None
            self._candidate_streak = 0
            self._mismatch_streak = 0
            return RecognitionResult(
                status="no_face", user_id=None, name="NO FACE", confidence=0.0, bbox=None
            )

        self._missed_streak = 0
        uid, name, raw_sim = self._score_embedding(embedding)
        scaled_pct = float(np.clip((raw_sim - 0.25) / 0.60, 0.0, 1.0) * 100.0)
        self._smoothed_confidence = (
            self._ema_alpha * scaled_pct + (1.0 - self._ema_alpha) * self._smoothed_confidence
        )

        if uid is None:
            self._candidate_streak = 0
            if self._locked_user is not None:
                self._mismatch_streak += 1
                if self._mismatch_streak < self._unlock_frames:
                    l_uid, l_name = self._locked_user
                    return RecognitionResult(
                        status="locked",
                        user_id=l_uid,
                        name=l_name,
                        confidence=self._smoothed_confidence,
                        bbox=bbox,
                    )
                self._locked_user = None
                self._candidate_user_id = None
            return RecognitionResult(
                status="unknown",
                user_id=None,
                name="UNKNOWN",
                confidence=self._smoothed_confidence,
                bbox=bbox,
            )

        self._mismatch_streak = 0
        if self._locked_user is not None and uid == self._locked_user[0]:
            self._candidate_user_id = uid
            self._candidate_streak = self._lock_frames
            return RecognitionResult(
                status="locked",
                user_id=uid,
                name=name,
                confidence=self._smoothed_confidence,
                bbox=bbox,
            )

        if uid == self._candidate_user_id:
            self._candidate_streak += 1
        else:
            self._candidate_user_id = uid
            self._candidate_streak = 1

        if self._candidate_streak >= self._lock_frames:
            self._locked_user = (uid, name)
            return RecognitionResult(
                status="locked",
                user_id=uid,
                name=name,
                confidence=self._smoothed_confidence,
                bbox=bbox,
            )
        return RecognitionResult(
            status="verifying",
            user_id=uid,
            name=name,
            confidence=self._smoothed_confidence,
            bbox=bbox,
        )


class FaceRecognizer:
    # InsightFace wrapper running inference on downscaled frames while keeping 720p coordinates
    def __init__(
        self,
        hardware: HardwareProfile,
        matcher: FaceMatcher,
        infer_width: int = 640,
        infer_height: int = 360,
    ) -> None:
        from insightface.app import FaceAnalysis

        self._matcher = matcher
        self._infer_size = (infer_width, infer_height)
        self._last_center: tuple[float, float] | None = None
        self._app = FaceAnalysis(name="buffalo_sc", providers=hardware.onnx_providers)
        ctx_id = 0 if "CUDAExecutionProvider" in hardware.onnx_providers else -1
        self._app.prepare(ctx_id=ctx_id, det_size=(320, 320))

    def extract_embedding(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, int]:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, self._infer_size)
        faces = self._app.get(small)
        primary = select_primary_face(faces, self._last_center)
        if primary is None:
            return None, None, 0

        x1, y1, x2, y2 = primary.bbox
        self._last_center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        sx = w / self._infer_size[0]
        sy = h / self._infer_size[1]
        bbox = (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))
        return np.asarray(primary.normed_embedding, dtype=np.float32), bbox, len(faces)

    def process_frame(self, frame: np.ndarray) -> RecognitionResult:
        emb, bbox, _ = self.extract_embedding(frame)
        result = self._matcher.step(emb, bbox)
        if result.status == "no_face":
            self._last_center = None
        return result


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    alice = rng.normal(size=512).astype(np.float32)
    alice /= np.linalg.norm(alice)
    matcher = FaceMatcher(enrolled=[(1, "Alice", alice)], lock_frames=3)
    res = None
    for _ in range(3):
        res = matcher.step(alice, bbox=(100, 100, 300, 300))
    assert res is not None and res.status == "locked" and res.name == "Alice"
    print(f"recognizer.py self-test passed: {res}")
