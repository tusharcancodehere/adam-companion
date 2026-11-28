# Application entrypoint for Adam: full-screen RoboEyes + 720p30fps face lock + voice loop
import argparse
import asyncio
import contextlib
import ctypes
import sys
import threading
import time
import warnings
from pathlib import Path

# Allow running `python src/ai_assistant/main.py` directly without `-m`
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import cv2  # noqa: E402

from ai_assistant.audio import SentenceStreamSplitter, SpeechListener, SpeechSpeaker  # noqa: E402
from ai_assistant.config import Settings  # noqa: E402
from ai_assistant.db import Repository, open_db  # noqa: E402
from ai_assistant.device import resolve_hardware  # noqa: E402
from ai_assistant.llm import GenAIRouter, build_system_prompt, format_contents  # noqa: E402
from ai_assistant.vision import (  # noqa: E402
    CameraStream,
    FaceMatcher,
    FaceRecognizer,
    RecognitionResult,
    RoboEyes,
    draw_confidence_hud,
)
from ai_assistant.vision.enroll import enroll_user  # noqa: E402

# Suppress noisy upstream deprecation warnings from torch.jit and insightface/skimage
warnings.filterwarnings("ignore", category=FutureWarning)


def _get_display_mode(fallback_w: int, fallback_h: int) -> tuple[int, int, int]:
    # Query native Windows monitor size and refresh rate (>= 60 Hz) for 1:1 sharpness
    if sys.platform != "win32":
        return fallback_w, fallback_h, 60
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        w = int(user32.GetSystemMetrics(0)) or fallback_w
        h = int(user32.GetSystemMetrics(1)) or fallback_h

        class _DEVMODEW(ctypes.Structure):
            _fields_ = [
                ("dmDeviceName", ctypes.c_wchar * 32),
                ("dmSpecVersion", ctypes.c_uint16),
                ("dmDriverVersion", ctypes.c_uint16),
                ("dmSize", ctypes.c_uint16),
                ("dmDriverExtra", ctypes.c_uint16),
                ("dmFields", ctypes.c_uint32),
                ("dmPositionX", ctypes.c_int32),
                ("dmPositionY", ctypes.c_int32),
                ("dmDisplayOrientation", ctypes.c_uint32),
                ("dmDisplayFixedOutput", ctypes.c_uint32),
                ("dmColor", ctypes.c_int16),
                ("dmDuplex", ctypes.c_int16),
                ("dmYResolution", ctypes.c_int16),
                ("dmTTOption", ctypes.c_int16),
                ("dmCollate", ctypes.c_int16),
                ("dmFormName", ctypes.c_wchar * 32),
                ("dmLogPixels", ctypes.c_uint16),
                ("dmBitsPerPel", ctypes.c_uint32),
                ("dmPelsWidth", ctypes.c_uint32),
                ("dmPelsHeight", ctypes.c_uint32),
                ("dmDisplayFlags", ctypes.c_uint32),
                ("dmDisplayFrequency", ctypes.c_uint32),
            ]

        dm = _DEVMODEW()
        dm.dmSize = ctypes.sizeof(_DEVMODEW)
        hz = 60
        if user32.EnumDisplaySettingsW(None, -1, ctypes.byref(dm)) and dm.dmDisplayFrequency > 0:
            hz = max(60, int(dm.dmDisplayFrequency))
        return w, h, hz
    except Exception:
        return fallback_w, fallback_h, 60


async def run_assistant(settings: Settings) -> None:
    hardware = resolve_hardware(settings.device_preference)
    disp_w, disp_h, target_hz = _get_display_mode(settings.camera_width, settings.camera_height)
    print(
        f"{settings.assistant_name} starting on {hardware.device} "
        f"(display={disp_w}x{disp_h}@{target_hz}Hz, whisper={hardware.whisper_compute_type})"
    )

    conn = await open_db(settings.db_path)
    repo = Repository(conn)
    await repo.init_schema()
    session_id = await repo.start_session()
    enrolled = await repo.load_all_embeddings()

    matcher = FaceMatcher(
        enrolled=enrolled,
        similarity_threshold=settings.face_similarity_threshold,
        margin_threshold=settings.face_margin_threshold,
        lock_frames=settings.face_lock_frames,
        unlock_frames=settings.face_unlock_frames,
    )
    recognizer = FaceRecognizer(hardware=hardware, matcher=matcher)
    cam = CameraStream(
        index=settings.camera_index,
        width=settings.camera_width,
        height=settings.camera_height,
        fps=settings.camera_fps,
    )
    eyes = RoboEyes(width=disp_w, height=disp_h, eye_color=settings.eye_color_bgr)
    router = GenAIRouter(api_keys=settings.api_keys_list, model_chain=settings.model_chain_list)

    loop = asyncio.get_running_loop()
    utterance_queue: asyncio.Queue[str] = asyncio.Queue()
    mute_event = threading.Event()
    listener = SpeechListener(
        model_name=settings.whisper_model,
        hardware=hardware,
        out_queue=utterance_queue,
        loop=loop,
        mute_event=mute_event,
    )
    speaker = SpeechSpeaker(
        engine=settings.tts_engine,
        kokoro_voice=settings.tts_voice,
        edge_voice=settings.edge_tts_voice,
        mute_event=mute_event,
    )

    stop_event = asyncio.Event()
    latest_recognition = RecognitionResult(
        status="no_face", user_id=None, name="NO FACE", confidence=0.0
    )
    ai_state = "listening"  # listening | thinking | speaking

    win_name = settings.assistant_name
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    if settings.fullscreen_ui:
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    async def recognition_loop() -> None:
        # Run InsightFace independently in the background so eye rendering never stalls
        nonlocal latest_recognition
        last_logged_status, last_logged_uid = None, None
        while not stop_event.is_set():
            frame, _ = cam.read()
            if frame is None:
                await asyncio.sleep(0.02)
                continue
            latest_recognition = await asyncio.to_thread(recognizer.process_frame, frame)
            if (
                latest_recognition.status != last_logged_status
                or latest_recognition.user_id != last_logged_uid
            ):
                last_logged_status, last_logged_uid = (
                    latest_recognition.status,
                    latest_recognition.user_id,
                )
                await repo.log_recognition_event(
                    session_id,
                    latest_recognition.user_id,
                    latest_recognition.confidence,
                    latest_recognition.status,
                )
            await asyncio.sleep(0.03)

    async def render_loop() -> None:
        # Render RoboEyes at native monitor Hz (>= 60 Hz) using real elapsed dt
        show_pip = False
        frame_budget = 1.0 / target_hz
        last_t = time.perf_counter()

        while not stop_event.is_set():
            now = time.perf_counter()
            dt = max(0.001, now - last_t)
            last_t = now

            is_idle = latest_recognition.bbox is None
            if latest_recognition.bbox is not None:
                x1, y1, x2, y2 = latest_recognition.bbox
                nx = -(((x1 + x2) * 0.5 / settings.camera_width) * 2.0 - 1.0)
                ny = ((y1 + y2) * 0.5 / settings.camera_height) * 2.0 - 1.0
                eyes.set_gaze(nx, ny)

            if ai_state == "thinking":
                eyes.set_mood("thinking")
            elif ai_state == "speaking":
                eyes.set_mood("happy")
            elif latest_recognition.status == "locked":
                eyes.set_mood("curious")
            else:
                eyes.set_mood("default")

            eyes.step(dt=dt, idle=is_idle)
            status_line = (
                f"{settings.assistant_name.upper()}  |  {latest_recognition.name} "
                f"({latest_recognition.confidence:.0f}%)  |  {ai_state.upper()}  "
                "|  [C] PiP  [Q] Quit"
            )
            display = eyes.render(status_line)

            if show_pip:
                frame, fps = cam.read()
                if frame is not None:
                    hud = draw_confidence_hud(
                        frame, latest_recognition, fps, hardware.device, router.active_model
                    )
                    pip = cv2.resize(hud, (320, 180))
                    display[16:196, disp_w - 336 : disp_w - 16] = pip

            cv2.imshow(win_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                stop_event.set()
                break
            if key == ord("c"):
                show_pip = not show_pip

            elapsed = time.perf_counter() - now
            await asyncio.sleep(max(0.001, frame_budget - elapsed))

    async def voice_loop() -> None:
        nonlocal ai_state
        while not stop_event.is_set():
            try:
                user_text = await asyncio.wait_for(utterance_queue.get(), timeout=0.25)
            except TimeoutError:
                continue

            active_uid = latest_recognition.user_id
            active_name = latest_recognition.name if active_uid is not None else None
            print(f"\n[{active_name or 'USER'}]: {user_text}")

            history = await repo.get_recent_messages(session_id, limit=12)
            await repo.save_message(session_id, "user", user_text, user_id=active_uid)

            ai_state = "thinking"
            splitter = SentenceStreamSplitter()
            sentence_q: asyncio.Queue[str | None] = asyncio.Queue()
            speak_task = asyncio.create_task(speaker.speak_stream(sentence_q))
            full_reply: list[str] = []
            meta: dict = {}

            try:
                print(f"[{settings.assistant_name}]: ", end="", flush=True)
                async for chunk in router.stream_response(
                    format_contents(history, user_text),
                    build_system_prompt(active_name, settings.assistant_name),
                    telemetry_out=meta,
                ):
                    full_reply.append(chunk)
                    print(chunk, end="", flush=True)
                    for sentence in splitter.feed(chunk):
                        ai_state = "speaking"
                        await sentence_q.put(sentence)

                tail = splitter.flush()
                if tail:
                    ai_state = "speaking"
                    await sentence_q.put(tail)
                print()
                await sentence_q.put(None)
                await speak_task
            finally:
                if not speak_task.done():
                    speak_task.cancel()
                ai_state = "listening"
            telemetry = meta.get("telemetry")
            await repo.save_message(
                session_id=session_id,
                role="assistant",
                content="".join(full_reply).strip(),
                user_id=active_uid,
                model_used=telemetry.model_used if telemetry else None,
                key_slot=telemetry.key_slot if telemetry else None,
                latency_ms=telemetry.latency_ms if telemetry else None,
            )

    cam.start()
    listener.start()
    try:
        await asyncio.gather(recognition_loop(), render_loop(), voice_loop())
    finally:
        stop_event.set()
        listener.stop()
        cam.stop()
        cv2.destroyAllWindows()
        await repo.end_session(session_id)
        await conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai_assistant", description="Adam: Full-Screen RoboEyes + Face + Voice AI"
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="Start full-screen Adam RoboEyes assistant (default)")
    enroll_cmd = sub.add_parser("enroll", help="Enroll a human face into SQLite")
    enroll_cmd.add_argument("--name", required=True, help="Person's display name")
    enroll_cmd.add_argument("--samples", type=int, default=10, help="Frames to capture")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = Settings()
    if args.command == "enroll":
        asyncio.run(
            enroll_user(
                args.name,
                settings,
                resolve_hardware(settings.device_preference),
                samples=args.samples,
            )
        )
    else:
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(run_assistant(settings))


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        assert build_parser().parse_args([]).command is None
        print("main.py self-test passed.")
    else:
        main()
