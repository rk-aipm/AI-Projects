from __future__ import annotations

import pyttsx3
from typing import Optional


class TextToSpeech:
    def __init__(self, rate: Optional[int] = None, volume: Optional[float] = None, voice: Optional[str] = None) -> None:
        self.engine = pyttsx3.init()
        if rate is not None:
            self.engine.setProperty("rate", rate)
        if volume is not None:
            self.engine.setProperty("volume", volume)
        if voice is not None:
            self.engine.setProperty("voice", voice)

    def say(self, text: str) -> None:
        if not text:
            return
        self.engine.say(text)
        self.engine.runAndWait()