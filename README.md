# WhatsApp Voice Message Transcription & Summary Tool

Local tool (macOS and Linux, including Raspberry Pi) that automatically transcribes incoming WhatsApp voice messages and replies with a structured summary + full transcription.

## Features

- 🎙️ **Transcription**: faster-whisper aliases, Hugging Face Whisper repos, or Qwen3-ASR models such as Qwen/Qwen3-ASR-0.6B
- 📝 **Summarization**: Configurable LLM (local or API)
- 🔒 **Privacy-first**: Local processing where possible
- 🚦 **Smart Routing**: Whitelist/blacklist controls
- ⚙️ **Config-driven**: YAML config + Markdown prompts

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt
npm install

# Configure
cp config.example.yaml config.yaml
# Edit config.yaml with your settings

# Run
python -m src.main
```

## Requirements

- macOS or Linux (Raspberry Pi supported)
- For WhatsApp integration options
- Python 3.10+
- Node.js 20+ for the WhatsApp Web bridge
- Whisper model files (auto-downloaded on first run)
- For Hugging Face Whisper repos: transformers + torch
- For Qwen3-ASR models: qwen-asr

## Memory Notes

If you are using Ollama locally for summarization and want to reduce steady-state memory pressure, set `api.provider: ollama` and `api.keep_alive: "0s"` in [config.example.yaml](config.example.yaml). That uses Ollama's native API and unloads the summarizer model after each response instead of keeping it resident.

## WhatsApp Bridge

This is mainly a Python project, but the WhatsApp Web integration runs through a small Node.js bridge in [src/integrations/wa-bridge.js](src/integrations/wa-bridge.js). That bridge uses `whatsapp-web.js` because there is no maintained pure-Python equivalent for WhatsApp Web sessions.

If startup fails with `Cannot find module 'whatsapp-web.js'`, the Python daemon is fine but the Node dependencies are missing. Run `npm install` in the project root and start the daemon again. The QR code is printed directly in the CLI once the bridge emits it.

## Transcription Models

The `models.transcription` value accepts:

- built-in faster-whisper model names like `small`, `medium`, `large-v3`
- a local converted Whisper model path
- a Hugging Face Whisper repository like `primeline/whisper-large-v3-german`
- a Qwen3-ASR checkpoint like `Qwen/Qwen3-ASR-0.6B`
- a Canary (transcribe.cpp) GGUF repository like `handy-computer/canary-180m-flash-gguf`

## Architecture

```
src/
  main.py              # Entry point / daemon
  config.py            # Config loader
  audio/               # Audio extraction & preprocessing
  transcription.py     # ASR engine (Whisper + Qwen3-ASR)
  summarization.py     # LLM summarization
  routing.py           # Whitelist/blacklist logic
  prompts/             # Markdown prompt files
  integrations/        # WhatsApp bridge implementations
```

## License

MIT
