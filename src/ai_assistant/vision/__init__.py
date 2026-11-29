# Vision package: 720p30fps camera, local face recognition, HUD, RoboEyes, and enrollment
from ai_assistant.vision.camera import CameraStream
from ai_assistant.vision.hud import draw_confidence_hud
from ai_assistant.vision.recognizer import (
    FaceMatcher,
    FaceRecognizer,
    RecognitionResult,
    select_primary_face,
)
from ai_assistant.vision.robo_eyes import EyeAnimation, EyeMood, RoboEyes

__all__ = [
    "CameraStream",
    "EyeAnimation",
    "EyeMood",
    "FaceMatcher",
    "FaceRecognizer",
    "RecognitionResult",
    "RoboEyes",
    "draw_confidence_hud",
    "select_primary_face",
]

if __name__ == "__main__":
    print("vision package exports:", __all__)
