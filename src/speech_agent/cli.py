from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.console import Console
from rich.panel import Panel
from dotenv import load_dotenv

from .asr import ASRTranscriber
from .llm import LLMClient, ChatMessage
from .tts import TextToSpeech

load_dotenv()

console = Console()


def record_microphone(duration_seconds: int, samplerate: int = 16000, channels: int = 1) -> np.ndarray:
    console.print(f"[bold]Recording[/bold] for {duration_seconds}s... (speak now)")
    audio = sd.rec(int(duration_seconds * samplerate), samplerate=samplerate, channels=channels, dtype="float32")
    sd.wait()
    return audio.squeeze()


def save_wav(samples: np.ndarray, path: str, samplerate: int = 16000) -> None:
    sf.write(path, samples, samplerate)


SYSTEM_PROMPT = (
    "You are a helpful, concise voice assistant. Answer clearly in a few sentences."
)


@dataclass
class CLIConfig:
    record_seconds: int = int(os.getenv("RECORD_SECONDS", "5"))
    samplerate: int = 16000


class SpeechAgentCLI:
    def __init__(self, asr: Optional[ASRTranscriber] = None, llm: Optional[LLMClient] = None, tts: Optional[TextToSpeech] = None) -> None:
        self.asr = asr or ASRTranscriber()
        self.llm = llm or LLMClient()
        self.tts = tts or TextToSpeech()
        self.config = CLIConfig()
        self.chat_history: list[ChatMessage] = [ChatMessage(role="system", content=SYSTEM_PROMPT)]

    def run_once(self) -> bool:
        try:
            samples = record_microphone(self.config.record_seconds, samplerate=self.config.samplerate)
        except Exception as e:
            console.print(f"[red]Recording failed:[/red] {e}")
            return False

        with tempfile.TemporaryDirectory() as td:
            wav_path = os.path.join(td, "input.wav")
            save_wav(samples, wav_path, samplerate=self.config.samplerate)

            try:
                text, _segs = self.asr.transcribe(wav_path)
            except Exception as e:
                console.print(f"[red]Transcription failed:[/red] {e}")
                return False

        if not text.strip():
            console.print("[yellow]Heard nothing. Try again.[/yellow]")
            return True

        console.print(Panel.fit(text, title="You said", style="bold cyan"))

        self.chat_history.append(ChatMessage(role="user", content=text))
        try:
            reply = self.llm.chat(self.chat_history)
        except Exception as e:
            console.print(f"[red]LLM failed:[/red] {e}")
            return False

        if reply:
            self.chat_history.append(ChatMessage(role="assistant", content=reply))
            console.print(Panel.fit(reply, title="Assistant", style="bold green"))
            try:
                self.tts.say(reply)
            except Exception as e:
                console.print(f"[yellow]TTS failed:[/yellow] {e}")
        else:
            console.print("[yellow]No response from LLM.[/yellow]")

        return True

    def loop(self) -> None:
        console.print("Press Ctrl+C to exit. Each turn records once.")
        while True:
            ok = self.run_once()
            if not ok:
                time.sleep(1)
            time.sleep(0.25)


def main() -> None:
    cli = SpeechAgentCLI()
    cli.loop()


if __name__ == "__main__":
    main()