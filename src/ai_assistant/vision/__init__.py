"""Vision package: 720p30fps camera, local face recognition, HUD, and enrollment."""

from ai_assistant.vision.camera import CameraStream
from ai_assistant.vision.hud import draw_confidence_hud
from ai_assistant.vision.recognizer import FaceMatcher, FaceRecognizer, RecognitionResult

__all__ = [
    "CameraStream",
    "FaceMatcher",
    "FaceRecognizer",
    "RecognitionResult",
    "draw_confidence_hud",
]


if __name__ == "__main__":
    print("vision package exports:", __all__)
