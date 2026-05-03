# WhatsApp Voice Message Transcription & Summary Tool

Local macOS tool that automatically transcribes incoming WhatsApp voice messages and replies with a structured summary + full transcription.

## Features

- 🎙️ **Transcription**: Whisper large-v3 (local, German-first)
- 📝 **Summarization**: Configurable LLM (local or API)
- 🔒 **Privacy-first**: Local processing where possible
- 🚦 **Smart Routing**: Whitelist/blacklist controls
- ⚙️ **Config-driven**: YAML config + Markdown prompts

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Configure
cp config.example.yaml config.yaml
# Edit config.yaml with your settings

# Run
python src/main.py
```

## Requirements

- macOS (for WhatsApp integration options)
- Python 3.10+
- Whisper model files (auto-downloaded on first run)

## Architecture

```
src/
  main.py              # Entry point / daemon
  config.py            # Config loader
  audio/               # Audio extraction & preprocessing
  transcription.py     # Whisper engine
  summarization.py     # LLM summarization
  routing.py           # Whitelist/blacklist logic
  prompts/             # Markdown prompt files
  integrations/        # WhatsApp bridge implementations
```

## License

MIT
