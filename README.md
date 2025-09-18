# Speech Language Model Agent

An end-to-end speech agent that:

- Listens via your microphone
- Transcribes speech to text (ASR: faster-whisper)
- Generates a response using an LLM (OpenAI by default)
- Speaks the response aloud (TTS: pyttsx3)

## Requirements

- Python 3.10+
- Linux/macOS (Windows may work, untested)
- For microphone recording: PortAudio runtime
  - Linux: `sudo apt-get update && sudo apt-get install -y libportaudio2`
  - macOS: `brew install portaudio`
- For TTS on Linux: `espeak` is typically required for `pyttsx3`
  - Linux: `sudo apt-get install -y espeak` (or `espeak-ng`)

## Quickstart

1) Create a virtual environment and activate it:

```bash
python -m venv .venv
source .venv/bin/activate
```

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Configure your environment:

- Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
- Optionally set `ASR_MODEL_SIZE` (default: `small`).
- Optionally set `LLM_MODEL` (default: `gpt-4o-mini`).

4) Ensure `src` is on your Python path when running:

```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
```

5) Run the CLI:

```bash
python -m speech_agent.cli
```

You will be prompted to record a short audio clip. The agent will:
- Record audio from your mic
- Transcribe using faster-whisper
- Generate a response with OpenAI
- Speak the response out loud

## Project Structure

```
src/
  speech_agent/
    __init__.py
    asr.py        # faster-whisper wrapper
    llm.py        # OpenAI Chat Completions wrapper
    tts.py        # pyttsx3 TTS wrapper
    cli.py        # simple CLI loop
```

## Configuration

Environment variables (via `.env` or exported in your shell):

- `OPENAI_API_KEY`: Required for LLM responses
- `ASR_MODEL_SIZE`: Whisper model size (e.g., `tiny`, `base`, `small`, `medium`, `large-v3`). Default: `small`
- `ASR_COMPUTE_TYPE`: Compute type for faster-whisper (`int8`, `int8_float16`, `float16`, `float32`). Default: `int8`
- `LLM_MODEL`: OpenAI model name (default `gpt-4o-mini`)
- `RECORD_SECONDS`: Default recording duration in seconds (default `5`)

## Troubleshooting

- If `ModuleNotFoundError: speech_agent`, ensure you exported `PYTHONPATH` to include `src`.
- If microphone recording fails, verify PortAudio is installed and pick the right input device using `sd.query_devices()`; you can also set `sd.default.device = (input_id, output_id)` in `cli.py`.
- On first ASR run, model weights may download; check your internet connection.
- If TTS fails on Linux, install `espeak` or `espeak-ng`.

## License

MIT