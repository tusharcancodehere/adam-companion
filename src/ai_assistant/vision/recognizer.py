"""Local human face recognition with cosine matching, EMA smoothing, and hysteresis."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from ai_assistant.device import HardwareProfile

RecognitionStatus = Literal["locked", "verifying", "unknown", "no_face"]


@dataclass(slots=True)
class RecognitionResult:
    """Current face recognition state for HUD rendering and assistant context."""

    status: RecognitionStatus
    user_id: int | None
    name: str
    confidence: float  # 0.0 to 100.0
    bbox: tuple[int, int, int, int] | None = None


class FaceMatcher:
    """Deterministic matcher over enrolled embeddings with temporal smoothing."""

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

        # Hysteresis state
        self._locked_user: tuple[int, str] | None = None
        self._candidate_user_id: int | None = None
        self._candidate_streak = 0
        self._missed_streak = 0
        self._smoothed_confidence = 0.0

    def update_enrolled(self, enrolled: list[tuple[int, str, np.ndarray]]) -> None:
        """Refresh enrolled embeddings without recreating the matcher."""
        self._enrolled = enrolled

    def _score_embedding(self, embedding: np.ndarray) -> tuple[int | None, str, float]:
        """Return (user_id, name, raw_similarity) or (None, 'UNKNOWN', best_sim)."""
        if not self._enrolled:
            return None, "UNKNOWN", 0.0

        vec = np.asarray(embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            return None, "UNKNOWN", 0.0
        vec = vec / norm

        # Track best similarity per user_id so multiple samples per user don't block margin.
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
        self,
        embedding: np.ndarray | None,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> RecognitionResult:
        """Advance the recognition state machine by one frame."""
        if embedding is None:
            self._candidate_streak = 0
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
            return RecognitionResult(
                status="no_face",
                user_id=None,
                name="NO FACE",
                confidence=0.0,
                bbox=None,
            )

        self._missed_streak = 0
        uid, name, raw_sim = self._score_embedding(embedding)
        # Map cosine similarity [0.25 .. 0.85] -> [0% .. 100%] for an intuitive meter.
        scaled_pct = float(np.clip((raw_sim - 0.25) / 0.60, 0.0, 1.0) * 100.0)
        self._smoothed_confidence = (
            self._ema_alpha * scaled_pct + (1.0 - self._ema_alpha) * self._smoothed_confidence
        )

        if uid is None:
            self._candidate_streak = 0
            if self._locked_user is not None:
                l_uid, l_name = self._locked_user
                return RecognitionResult(
                    status="verifying",
                    user_id=l_uid,
                    name=l_name,
                    confidence=self._smoothed_confidence,
                    bbox=bbox,
                )
            return RecognitionResult(
                status="unknown",
                user_id=None,
                name="UNKNOWN",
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
    """InsightFace wrapper that runs inference on downscaled frames for 30fps smoothness."""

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
        self._app = FaceAnalysis(name="buffalo_sc", providers=hardware.onnx_providers)
        ctx_id = 0 if "CUDAExecutionProvider" in hardware.onnx_providers else -1
        self._app.prepare(ctx_id=ctx_id, det_size=(320, 320))

    def extract_embedding(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, int]:
        """Detect faces and return (primary_embedding, 720p_bbox, face_count)."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, self._infer_size)
        faces = self._app.get(small)
        if not faces:
            return None, None, 0

        # Pick the largest face in frame as the active speaker/user.
        primary = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        sx = w / self._infer_size[0]
        sy = h / self._infer_size[1]
        x1, y1, x2, y2 = primary.bbox
        bbox = (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))
        return np.asarray(primary.normed_embedding, dtype=np.float32), bbox, len(faces)

    def process_frame(self, frame: np.ndarray) -> RecognitionResult:
        """Run detection + embedding + deterministic state machine on a 720p frame."""
        emb, bbox, _ = self.extract_embedding(frame)
        return self._matcher.step(emb, bbox)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    alice = rng.normal(size=512).astype(np.float32)
    alice /= np.linalg.norm(alice)
    bob = rng.normal(size=512).astype(np.float32)
    bob /= np.linalg.norm(bob)

    matcher = FaceMatcher(enrolled=[(1, "Alice", alice), (2, "Bob", bob)], lock_frames=3)
    res = None
    for _ in range(3):
        res = matcher.step(alice, bbox=(100, 100, 300, 300))
    assert res is not None and res.status == "locked" and res.name == "Alice"
    print(f"recognizer.py self-test passed: {res}")
