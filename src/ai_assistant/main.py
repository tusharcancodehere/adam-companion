# Application entrypoint for Adam: full-screen RoboEyes + 720p30fps face lock + voice loop
import argparse
import asyncio
import contextlib
import ctypes
import re
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

# Allow running `python src/ai_assistant/main.py` directly without `-m`
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import cv2  # noqa: E402

from ai_assistant.audio import (  # noqa: E402
    SentenceStreamSplitter,
    SpeechListener,
    SpeechSpeaker,
    play_cue,
)
from ai_assistant.audio.sfx import CueKind  # noqa: E402
from ai_assistant.config import Settings  # noqa: E402
from ai_assistant.db import Repository, open_db  # noqa: E402
from ai_assistant.device import resolve_hardware  # noqa: E402
from ai_assistant.llm import GenAIRouter, build_system_prompt, format_contents  # noqa: E402
from ai_assistant.tools import JarvisToolkit  # noqa: E402
from ai_assistant.vision import (  # noqa: E402
    CameraStream,
    EyeAnimation,
    EyeMood,
    FaceMatcher,
    FaceRecognizer,
    RecognitionResult,
    RoboEyes,
    draw_confidence_hud,
)
from ai_assistant.vision.enroll import enroll_user  # noqa: E402

# Suppress noisy upstream deprecation warnings from torch.jit and insightface/skimage
warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass(slots=True)
class _EyeTransitionState:
    prev_rec_status: str = "no_face"
    prev_user_id: int | None = None
    no_face_since: float | None = None
    greet_until: float = 0.0
    error_until: float = 0.0
    pending_animation: EyeAnimation | None = None


def _resolve_eye_state(
    ai_state: str,
    recognition: RecognitionResult,
    now: float,
    tracker: _EyeTransitionState,
    greet_duration: float = 1.6,
    sleepy_after_seconds: float = 20.0,
) -> tuple[EyeMood, EyeAnimation | None, bool, bool]:
    # Pure, unit-testable mapping from AI & face-recognition states to RoboEyes controls
    anim: EyeAnimation | None = tracker.pending_animation
    tracker.pending_animation = None

    if recognition.status == "locked" and (
        tracker.prev_rec_status != "locked" or tracker.prev_user_id != recognition.user_id
    ):
        tracker.greet_until = now + greet_duration
        if anim is None:
            anim = "wink"

    if recognition.status == "no_face":
        if tracker.no_face_since is None:
            tracker.no_face_since = now
    else:
        tracker.no_face_since = None

    tracker.prev_rec_status = recognition.status
    tracker.prev_user_id = recognition.user_id

    is_speaking = ai_state == "speaking"
    if now < tracker.error_until:
        mood: EyeMood = "sad" if is_speaking else "surprised"
    elif ai_state == "sleeping":
        mood = "sleepy"
    elif ai_state == "thinking":
        mood = "thinking"
    elif is_speaking:
        mood = "happy"
    elif now < tracker.greet_until:
        mood = "excited"
    elif recognition.status == "locked":
        mood = "curious"
    elif recognition.status == "verifying":
        mood = "scanning"
    elif recognition.status == "unknown":
        mood = "skeptical"
    elif (
        recognition.status == "no_face"
        and tracker.no_face_since is not None
        and (now - tracker.no_face_since) >= sleepy_after_seconds
    ):
        mood = "sleepy"
    else:
        mood = "default"

    is_listening = ai_state == "listening" and mood != "sleepy"
    return mood, anim, is_speaking, is_listening


_QUIT_PHRASES = frozenset(
    {
        "bye",
        "bye bye",
        "byebye",
        "goodbye",
        "good bye",
        "goodnight",
        "good night",
        "see you",
        "see ya",
        "see you later",
        "talk to you later",
        "quit",
        "exit",
        "shut down",
        "shutdown",
        "stop listening",
    }
)
_QUIT_PREFIX_RE = re.compile(r"^(?:ok(?:ay)?|hey|alright|well)\s+")


def _is_quit_phrase(text: str, assistant_name: str = "Adam") -> bool:
    # Match short spoken farewell/exit commands while ignoring normal sentences.
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return False
    name = assistant_name.strip().lower()
    if name:
        cleaned = re.sub(rf"\b{re.escape(name)}$", "", cleaned).strip()
    cleaned = _QUIT_PREFIX_RE.sub("", cleaned).strip()
    if name:
        cleaned = re.sub(rf"\b{re.escape(name)}$", "", cleaned).strip()
    return cleaned in _QUIT_PHRASES


_SLEEP_PHRASES = frozenset(
    {"go to sleep", "sleep", "take a nap", "standby", "stand by", "rest now"}
)
_WAKE_PREFIX_RE = re.compile(r"^(?:hey|ok(?:ay)?|hi|hello|wake up)\s+")


def _is_sleep_phrase(text: str, assistant_name: str = "Adam") -> bool:
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    cleaned = " ".join(cleaned.split())
    name = assistant_name.strip().lower()
    if name:
        cleaned = re.sub(rf"\b{re.escape(name)}$", "", cleaned).strip()
    return cleaned in _SLEEP_PHRASES


def _extract_wake_command(text: str, assistant_name: str = "Adam") -> tuple[bool, str]:
    # Return (woke_up, remaining_query) when text addresses the assistant by name or 'wake up'.
    cleaned = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
    if not cleaned:
        return False, ""
    name = assistant_name.strip().lower()
    if cleaned in ("wake up", f"wake up {name}", name, f"hey {name}", f"hi {name}"):
        return True, ""
    m = re.match(rf"^(?:hey|ok(?:ay)?|hi|hello|wake up)?\s*{re.escape(name)}\b\s*(.*)$", cleaned)
    if m:
        return True, m.group(1).strip()
    if cleaned.startswith("wake up "):
        return True, cleaned[len("wake up ") :].strip()
    return False, ""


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

    conn = None
    repo = None
    session_id = None
    cam = None
    listener = None
    toolkit = None
    window_created = False
    tasks: list[asyncio.Task] = []

    try:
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
        interrupt_event = threading.Event()

        def _trigger_barge_in() -> None:
            interrupt_event.set()

        listener = SpeechListener(
            model_name=settings.whisper_model,
            hardware=hardware,
            out_queue=utterance_queue,
            loop=loop,
            mute_event=mute_event,
            vad_threshold=settings.vad_threshold,
            silence_chunks_to_end=settings.silence_chunks_to_end,
            on_barge_in=_trigger_barge_in if settings.enable_voice_barge_in else None,
            barge_in_rms_threshold=settings.barge_in_rms_threshold,
        )
        speaker = SpeechSpeaker(
            engine=settings.tts_engine,
            kokoro_voice=settings.tts_voice,
            edge_voice=settings.edge_tts_voice,
            mute_event=mute_event,
            onnx_providers=hardware.onnx_providers,
        )

        stop_event = asyncio.Event()
        latest_recognition = RecognitionResult(
            status="no_face", user_id=None, name="NO FACE", confidence=0.0
        )
        frame_dims = (settings.camera_width, settings.camera_height)
        ai_state = "listening"  # listening | thinking | speaking
        eye_tracker = _EyeTransitionState()
        tts_lock = asyncio.Lock()

        async def _speak_locked(
            text: str,
            *,
            end_state: str = "listening",
            pre_cue: CueKind | None = None,
            post_cue: CueKind | None = None,
            eye_animation: EyeAnimation | None = None,
            suppress_errors: bool = True,
        ) -> None:
            # Serialize short spoken replies and cues under tts_lock.
            nonlocal ai_state

            def _on_start() -> None:
                nonlocal ai_state
                ai_state = "speaking"

            async with tts_lock:
                if stop_event.is_set():
                    return
                try:
                    if pre_cue is not None:
                        await asyncio.to_thread(play_cue, pre_cue, settings.enable_audio_fx, True)
                    if eye_animation is not None:
                        eye_tracker.pending_animation = eye_animation
                    if suppress_errors:
                        with contextlib.suppress(Exception):
                            await speaker.speak(text, on_playback_start=_on_start)
                    else:
                        await speaker.speak(text, on_playback_start=_on_start)
                    if post_cue is not None:
                        # Mute mic during the post-speech chime so it isn't heard as speech.
                        mute_event.set()
                        try:
                            await asyncio.to_thread(
                                play_cue, post_cue, settings.enable_audio_fx, True
                            )
                        finally:
                            mute_event.clear()
                finally:
                    ai_state = end_state

        async def _on_timer_done(label: str) -> None:
            if stop_event.is_set():
                return
            msg = f"Heads up, your {label} timer is up!"
            print(f"\n[{settings.assistant_name}]: {msg}")
            await _speak_locked(msg, pre_cue="timer", eye_animation="wink", suppress_errors=False)

        toolkit = JarvisToolkit(
            settings,
            on_timer_done=_on_timer_done,
            repo=repo,
            get_active_user_id=lambda: latest_recognition.user_id,
            get_latest_frame=lambda: cam.read()[0],
            vision_router=router,
        )
        gemini_tools = toolkit.gemini_tools()

        win_name = settings.assistant_name
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        window_created = True
        if settings.fullscreen_ui:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        async def recognition_loop() -> None:
            # Run InsightFace independently in the background so eye rendering never stalls.
            nonlocal latest_recognition, frame_dims
            last_logged_status, last_logged_uid = None, None
            while not stop_event.is_set():
                frame, _ = cam.read()
                if frame is None:
                    await asyncio.sleep(0.02)
                    continue
                fh, fw = frame.shape[:2]
                if fw > 0 and fh > 0:
                    frame_dims = (fw, fh)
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
                await asyncio.sleep(0.15)

        async def render_loop() -> None:
            # Render RoboEyes at native monitor Hz (>= 60 Hz) using real elapsed dt.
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
                    fw, fh = frame_dims
                    nx = -(((x1 + x2) * 0.5 / fw) * 2.0 - 1.0)
                    ny = ((y1 + y2) * 0.5 / fh) * 2.0 - 1.0
                    eyes.set_gaze(nx, ny)

                mood, anim, is_speaking, is_listening = _resolve_eye_state(
                    ai_state, latest_recognition, now, eye_tracker
                )
                eyes.set_mood(mood)
                eyes.set_speaking(is_speaking)
                eyes.set_listening(is_listening)
                if anim is not None:
                    eyes.play_animation(anim)

                eyes.step(dt=dt, idle=is_idle)
                hint = (
                    "[Space] Interrupt  [C] PiP  [Q] Quit"
                    if ai_state == "speaking"
                    else "[C] PiP  [Q] Quit"
                )
                status_line = (
                    f"{settings.assistant_name.upper()}  |  {latest_recognition.name} "
                    f"({latest_recognition.confidence:.0f}%)  |  {ai_state.upper()}  |  {hint}"
                )
                display = eyes.render(status_line)

                if show_pip and disp_w >= 352 and disp_h >= 212:
                    frame, fps = cam.read()
                    if frame is not None:
                        hud = draw_confidence_hud(
                            frame, latest_recognition, fps, hardware.device, router.active_model
                        )
                        pip = cv2.resize(hud, (320, 180))
                        display[16:196, disp_w - 336 : disp_w - 16] = pip

                cv2.imshow(win_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    stop_event.set()
                    break
                if key == ord(" ") and ai_state == "speaking":
                    interrupt_event.set()
                if key in (ord("c"), ord("C")):
                    show_pip = not show_pip
                try:
                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        stop_event.set()
                        break
                except cv2.error:
                    stop_event.set()
                    break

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

                if ai_state == "sleeping":
                    woke, rest = _extract_wake_command(user_text, settings.assistant_name)
                    if not woke:
                        continue
                    ai_state = "listening"
                    eye_tracker.pending_animation = "wink"
                    if not rest:
                        print(f"\n[{active_name or 'USER'}]: {user_text}")
                        wake_msg = f"I'm here{f', {active_name}' if active_name else ''}."
                        print(f"[{settings.assistant_name}]: {wake_msg}")
                        await _speak_locked(wake_msg, pre_cue="wake")
                        continue
                    play_cue("wake", enabled=settings.enable_audio_fx)
                    user_text = rest

                print(f"\n[{active_name or 'USER'}]: {user_text}")

                history = await repo.get_recent_messages(session_id, limit=12)
                memories = await repo.list_memories(user_id=active_uid, limit=10)
                await repo.save_message(session_id, "user", user_text, user_id=active_uid)

                if _is_sleep_phrase(user_text, settings.assistant_name):
                    sleep_msg = "Standing by."
                    print(f"[{settings.assistant_name}]: {sleep_msg}")
                    await _speak_locked(sleep_msg, end_state="sleeping", post_cue="sleep")
                    continue

                woke_while_awake, rest_awake = _extract_wake_command(
                    user_text, settings.assistant_name
                )
                if woke_while_awake and not rest_awake:
                    awake_msg = f"I'm already here{f', {active_name}' if active_name else ''}."
                    print(f"[{settings.assistant_name}]: {awake_msg}")
                    await _speak_locked(awake_msg)
                    continue

                if _is_quit_phrase(user_text, settings.assistant_name):
                    bye_reply = (
                        f"Goodbye{f', {active_name}' if active_name else ''}! Catch you later."
                    )
                    print(f"[{settings.assistant_name}]: {bye_reply}")
                    await _speak_locked(bye_reply)
                    stop_event.set()
                    break

                ai_state = "thinking"
                full_reply: list[str] = []
                meta: dict = {}
                sentence_q: asyncio.Queue[str | None] = asyncio.Queue()
                splitter = SentenceStreamSplitter()
                interrupt_event.clear()
                # Guard against a queued callback firing after finally resets ai_state.
                turn_done = threading.Event()

                def _on_start_speaking(done: threading.Event = turn_done) -> None:
                    nonlocal ai_state
                    if (
                        not done.is_set()
                        and not interrupt_event.is_set()
                        and not stop_event.is_set()
                    ):
                        ai_state = "speaking"

                async with tts_lock:
                    tts_task = asyncio.create_task(
                        speaker.speak_stream(
                            sentence_q,
                            on_playback_start=_on_start_speaking,
                            interrupt_event=interrupt_event,
                        )
                    )

                    try:
                        print(f"[{settings.assistant_name}]: ", end="", flush=True)
                        async for chunk in router.stream_response(
                            format_contents(history, user_text),
                            build_system_prompt(
                                active_name, settings.assistant_name, memories=memories
                            ),
                            telemetry_out=meta,
                            tools=gemini_tools,
                            tool_executor=toolkit.execute,
                        ):
                            if stop_event.is_set() or interrupt_event.is_set():
                                break
                            full_reply.append(chunk)
                            print(chunk, end="", flush=True)
                            for sent in splitter.feed(chunk):
                                await sentence_q.put(sent)
                        print()

                        tail = splitter.flush()
                        if tail and not stop_event.is_set() and not interrupt_event.is_set():
                            await sentence_q.put(tail)
                        await sentence_q.put(None)
                        await tts_task

                        telemetry = meta.get("telemetry")
                        if telemetry is None or telemetry.model_used in (
                            "offline-fallback",
                            "no-keys",
                        ):
                            play_cue("error", enabled=settings.enable_audio_fx)
                            eye_tracker.error_until = time.perf_counter() + 2.8
                            eye_tracker.pending_animation = "startle"
                    except asyncio.CancelledError:
                        tts_task.cancel()
                        await asyncio.gather(tts_task, return_exceptions=True)
                        raise
                    except Exception as exc:
                        tts_task.cancel()
                        await asyncio.gather(tts_task, return_exceptions=True)
                        print(f"[Voice] Turn error: {exc}")
                        play_cue("error", enabled=settings.enable_audio_fx)
                        eye_tracker.error_until = time.perf_counter() + 2.8
                        eye_tracker.pending_animation = "shake"
                    finally:
                        turn_done.set()
                        interrupt_event.clear()
                        ai_state = "listening"

                telemetry = meta.get("telemetry")
                reply_text = "".join(full_reply).strip()
                if (
                    reply_text
                    and telemetry is not None
                    and telemetry.model_used not in ("offline-fallback", "no-keys")
                ):
                    await repo.save_message(
                        session_id=session_id,
                        role="assistant",
                        content=reply_text,
                        user_id=active_uid,
                        model_used=telemetry.model_used,
                        key_slot=telemetry.key_slot,
                        latency_ms=telemetry.latency_ms,
                    )

        cam.start()
        listener.start()
        tasks = [
            asyncio.create_task(recognition_loop()),
            asyncio.create_task(render_loop()),
            asyncio.create_task(voice_loop()),
        ]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        stop_event.set()
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for t in done:
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    raise exc
    finally:
        if toolkit is not None:
            toolkit.cancel_timers()
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            import sounddevice as sd

            sd.stop()
        if window_created:
            with contextlib.suppress(Exception):
                cv2.destroyAllWindows()
        if listener is not None:
            with contextlib.suppress(Exception):
                listener.stop()
        if cam is not None:
            with contextlib.suppress(Exception):
                cam.stop()
        if repo is not None and session_id is not None:
            with contextlib.suppress(Exception):
                await repo.end_session(session_id)
        if conn is not None:
            with contextlib.suppress(Exception):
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
    if "--self-test" in sys.argv:
        assert build_parser().parse_args([]).command is None
        tr = _EyeTransitionState()
        rec_locked = RecognitionResult(
            status="locked", user_id=1, name="Alice", confidence=95.0, bbox=(100, 100, 300, 300)
        )
        m, anim, spk, lst = _resolve_eye_state("listening", rec_locked, 1.0, tr)
        assert (m, anim, spk, lst) == ("excited", "wink", False, True)
        m2, anim2, spk2, lst2 = _resolve_eye_state("speaking", rec_locked, 3.0, tr)
        assert (m2, anim2, spk2, lst2) == ("happy", None, True, False)
        print("main.py self-test passed.")
    else:
        main()
