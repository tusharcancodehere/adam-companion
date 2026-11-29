"""Audio package: faster-whisper STT listener and neural TTS speaker."""

from ai_assistant.audio.listener import SpeechListener
from ai_assistant.audio.sfx import play_cue
from ai_assistant.audio.speaker import SentenceStreamSplitter, SpeechSpeaker

__all__ = ["SentenceStreamSplitter", "SpeechListener", "SpeechSpeaker", "play_cue"]


if __name__ == "__main__":
    print("audio package exports:", __all__)
