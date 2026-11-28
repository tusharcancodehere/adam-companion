"""CLI entrypoint and live async orchestrator for vision, voice, LLM, and SQLite."""

import argparse
import asyncio
import contextlib
import threading

import cv2

from ai_assistant.audio import SentenceStreamSplitter, SpeechListener, SpeechSpeaker
from ai_assistant.config import Settings
from ai_assistant.db import Repository, open_db
from ai_assistant.device import resolve_hardware
from ai_assistant.llm import GenAIRouter, build_system_prompt, format_contents
from ai_assistant.vision import (
    CameraStream,
    FaceMatcher,
    FaceRecognizer,
    RecognitionResult,
    draw_confidence_hud,
)
from ai_assistant.vision.enroll import enroll_user


async def run_assistant(settings: Settings) -> None:
    """Run the 720p30fps recognition HUD alongside the async voice-to-Gemini loop."""
    hardware = resolve_hardware(settings.device_preference)
    print(
        f"Hardware resolved: device={hardware.device}, "
        f"whisper_compute={hardware.whisper_compute_type}, "
        f"onnx_providers={hardware.onnx_providers}"
    )

    conn = await open_db(settings.db_path)
    repo = Repository(conn)
    await repo.init_schema()
    session_id = await repo.start_session()
    enrolled = await repo.load_all_embeddings()
    print(f"Loaded {len(enrolled)} enrolled face embeddings from {settings.db_path}.")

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

    router = GenAIRouter(
        api_keys=settings.api_keys_list,
        model_chain=settings.model_chain_list,
    )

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

    async def vision_loop() -> None:
        nonlocal latest_recognition
        last_logged_status = None
        last_logged_uid = None
        frame_idx = 0

        while not stop_event.is_set():
            frame, fps = cam.read()
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            # Run recognition every 2nd frame to keep 720p30fps HUD silky smooth on CPU/GPU.
            if frame_idx % 2 == 0:
                latest_recognition = await asyncio.to_thread(recognizer.process_frame, frame)
                if (
                    latest_recognition.status != last_logged_status
                    or latest_recognition.user_id != last_logged_uid
                ):
                    last_logged_status = latest_recognition.status
                    last_logged_uid = latest_recognition.user_id
                    await repo.log_recognition_event(
                        session_id=session_id,
                        user_id=latest_recognition.user_id,
                        confidence=latest_recognition.confidence,
                        status=latest_recognition.status,
                    )
            frame_idx += 1

            hud_frame = draw_confidence_hud(
                frame=frame,
                result=latest_recognition,
                fps=fps,
                device_label=hardware.device,
                model_label=router.active_model,
            )
            cv2.imshow("AI Assistant (720p30fps) - Press Q to quit", hud_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
                break
            await asyncio.sleep(0.005)

    async def voice_loop() -> None:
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

            contents = format_contents(history, user_text)
            sys_prompt = build_system_prompt(active_name)

            splitter = SentenceStreamSplitter()
            full_reply: list[str] = []
            meta: dict = {}

            async for chunk in router.stream_response(contents, sys_prompt, telemetry_out=meta):
                full_reply.append(chunk)
                for sentence in splitter.feed(chunk):
                    print(f"[AI]: {sentence}")
                    await speaker.speak(sentence)

            tail = splitter.flush()
            if tail:
                print(f"[AI]: {tail}")
                await speaker.speak(tail)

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
        await asyncio.gather(vision_loop(), voice_loop())
    finally:
        stop_event.set()
        listener.stop()
        cam.stop()
        cv2.destroyAllWindows()
        await repo.end_session(session_id)
        await conn.close()


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="ai_assistant", description="Local Face + Voice AI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="Start the live 720p30fps assistant")

    enroll_cmd = sub.add_parser("enroll", help="Enroll a human face into SQLite")
    enroll_cmd.add_argument("--name", required=True, help="Person's display name")
    enroll_cmd.add_argument("--samples", type=int, default=10, help="Frames to capture")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    settings = Settings()

    if args.command == "enroll":
        hardware = resolve_hardware(settings.device_preference)
        asyncio.run(enroll_user(args.name, settings, hardware, samples=args.samples))
    elif args.command == "run":
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(run_assistant(settings))


if __name__ == "__main__":
    parser = build_parser()
    parsed = parser.parse_args(["run"])
    assert parsed.command == "run"
    print("main.py self-test passed (CLI parser verified).")
