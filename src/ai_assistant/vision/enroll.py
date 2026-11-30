# CLI helper to enroll a human face into SQLite from the 720p30fps camera.

import asyncio

import cv2

from ai_assistant.config import Settings
from ai_assistant.db import Repository, open_db
from ai_assistant.device import HardwareProfile, resolve_hardware
from ai_assistant.vision.camera import CameraStream
from ai_assistant.vision.recognizer import FaceMatcher, FaceRecognizer


async def enroll_user(
    name: str,
    settings: Settings,
    hardware: HardwareProfile,
    samples: int = 10,
) -> None:
    # Capture clear single-face frames and store normalized embeddings in SQLite.
    conn = await open_db(settings.db_path)
    cam: CameraStream | None = None
    win_title = "Face Enrollment (press Q or Esc to cancel)"
    captured = 0
    user_id = 0

    try:
        repo = Repository(conn)
        await repo.init_schema()
        user_id = await repo.get_or_create_user(name)

        matcher = FaceMatcher(enrolled=[])
        recognizer = FaceRecognizer(hardware=hardware, matcher=matcher)
        cam = CameraStream(
            index=settings.camera_index,
            width=settings.camera_width,
            height=settings.camera_height,
            fps=settings.camera_fps,
        )

        print(f"Enrolling '{name}'. Look naturally at the camera ({samples} samples needed)...")
        cam.start()
        while captured < samples:
            frame, _ = cam.read()
            if frame is None:
                await asyncio.sleep(0.02)
                continue

            emb, bbox, count = await asyncio.to_thread(recognizer.extract_embedding, frame)
            display = frame.copy()

            if count == 1 and emb is not None and bbox is not None:
                await repo.add_face_embedding(user_id, emb)
                captured += 1
                x1, y1, x2, y2 = bbox
                cv2.rectangle(display, (x1, y1), (x2, y2), (80, 220, 100), 2)
                cv2.putText(
                    display,
                    f"Enrolling {name}: {captured}/{samples}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (80, 220, 100),
                    2,
                )
                await asyncio.sleep(0.25)
            else:
                msg = "Multiple faces detected" if count > 1 else "Center your face in frame"
                cv2.putText(
                    display,
                    msg,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (40, 190, 255),
                    2,
                )

            cv2.imshow(win_title, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            try:
                if cv2.getWindowProperty(win_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        # Always release camera, OpenCV window, and DB connection on early init/capture failure.
        if cam is not None:
            cam.stop()
        cv2.destroyAllWindows()
        await conn.close()

    print(f"Enrollment complete: saved {captured} embeddings for '{name}' (user_id={user_id}).")


if __name__ == "__main__":
    hw = resolve_hardware("auto")
    print(f"enroll.py self-test: ready on {hw.device} ({hw.onnx_providers})")
