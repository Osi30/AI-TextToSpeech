# AI-TextToSpeech (MMS-TTS Vietnamese API)

A lightweight RESTful API built with **FastAPI** for Vietnamese Text-to-Speech (TTS) synthesis, powered by Meta's pretrained **`facebook/mms-tts-vie`** model via Hugging Face `transformers`.

## Features

- **Vietnamese Speech Synthesis:** Converts Vietnamese text into natural-sounding speech using the VITS-based `facebook/mms-tts-vie` model.
- **Fast Startup Preloading:** Loads the model and tokenizer once during FastAPI startup to ensure low-latency inference across requests.
- **In-Memory Audio Processing:** Generates `.WAV` audio streams directly in memory (`io.BytesIO`) using `soundfile` and returns Base64-encoded strings without disk I/O overhead.
- **Docker Ready:** Includes a `Dockerfile` and `requirements.txt` for containerized deployment.
