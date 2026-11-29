"""Threaded 720p30fps camera capture with latest-frame buffering."""

import threading
import time

import cv2
import numpy as np


class CameraStream:
    """Continuously reads frames on a background thread so inference never stalls I/O."""

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self._index = index
        self._width = width
        self._height = height
        self._fps = fps

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._measured_fps = 0.0

    def start(self) -> None:
        """Open the camera at 720p30fps and start the capture thread."""
        if self._running:
            return

        # CAP_DSHOW gives fast startup and reliable FPS control on Windows.
        cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self._index)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self._index}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        frame_count = 0
        window_start = time.perf_counter()
        cap = self._cap

        try:
            while self._running and cap is not None:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                if self._running:
                    with self._lock:
                        self._latest_frame = frame

                frame_count += 1
                elapsed = time.perf_counter() - window_start
                if elapsed >= 1.0:
                    self._measured_fps = frame_count / elapsed
                    frame_count = 0
                    window_start = time.perf_counter()
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                if self._cap is cap:
                    self._cap = None

    def read(self) -> tuple[np.ndarray | None, float]:
        """Return a copy of the latest frame and measured FPS."""
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
        return frame, self._measured_fps

    def stop(self) -> None:
        """Stop the background capture thread and release the camera."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            thread_alive = self._thread.is_alive()
            self._thread = None
            if thread_alive:
                # Worker is still blocked in cap.read(); its finally block will release cap.
                return
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


if __name__ == "__main__":
    cam = CameraStream(index=0, width=1280, height=720, fps=30)
    try:
        cam.start()
        time.sleep(0.5)
        frame, fps = cam.read()
        shape = frame.shape if frame is not None else None
        print(f"camera.py self-test: frame_shape={shape}, fps={fps:.1f}")
    except RuntimeError as exc:
        print(f"camera.py self-test skipped hardware check: {exc}")
    finally:
        cam.stop()
