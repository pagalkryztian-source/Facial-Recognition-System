from dataclasses import dataclass
from typing import Callable

from audio.voice import VoiceLines
from recognition.service import StudentService


@dataclass
class AppContext:
    service: StudentService
    capture_factory: Callable
    voice: VoiceLines
    engine: object = None        # FaceEngine, set once the model has loaded

    @property
    def db(self):
        return self.service.db
