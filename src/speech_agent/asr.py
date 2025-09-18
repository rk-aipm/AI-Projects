from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

from faster_whisper import WhisperModel


@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str


class ASRTranscriber:
    """Wrapper around faster-whisper for offline ASR.

    Lazily loads the model on first use to avoid long startup times.
    """

    def __init__(
        self,
        model_size: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        self.model_size = model_size or os.getenv("ASR_MODEL_SIZE", "small")
        self.compute_type = compute_type or os.getenv("ASR_COMPUTE_TYPE", "int8")
        self._model: WhisperModel | None = None

    def _ensure_model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(self.model_size, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_path: str) -> Tuple[str, List[TranscriptionSegment]]:
        model = self._ensure_model()
        segments, info = model.transcribe(audio_path)

        collected: List[TranscriptionSegment] = []
        full_text_parts: List[str] = []
        for seg in segments:
            collected.append(
                TranscriptionSegment(start=seg.start, end=seg.end, text=seg.text.strip())
            )
            full_text_parts.append(seg.text.strip())

        full_text = " ".join(p for p in full_text_parts if p)
        return full_text, collected