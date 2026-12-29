# WhatsApp Voice Transcriber

Local daemon that transcribes incoming WhatsApp voice messages and replies in
the chat with the transcript. Runs on macOS, Linux, and Raspberry Pi 4. Audio
processing and models stay on the machine.

## Requirements

- Python 3.10+
- Node.js 20+ for the WhatsApp Web bridge
- `ffmpeg` and `ffprobe`
- macOS or Linux (Raspberry Pi supported)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
npm install
./run_install_deep_filter.sh
cp config.example.yaml config.yaml
```

Edit `config.yaml` (`phone_number`, `models`, `routing`, `api`). On first start
the daemon prints a QR code; link it from WhatsApp under Settings > Linked
Devices.

```bash
./venv/bin/python -m src.main --daemon --config config.yaml
```

Process a single file without WhatsApp:

```bash
./venv/bin/python -m src.main --audio message.ogg --sender +49123456789
```

Session data is stored in `.wa-session/`. `config.yaml`, temp files, logs, and
downloaded binaries are gitignored.

## Configuration

See [config.example.yaml](config.example.yaml) for all keys.

- `phone_number`: your WhatsApp number. Replies only go to the sender or this
  number.
- `routing.whitelist` / `routing.blacklist`: optional sender filters.
- `features.remove_background_noise` (default `true`): runs DeepFilterNet3
  before transcription. Missing or failing binary falls back to the raw audio.
- `features.normalize_transcription` (default `true`): cleans the transcript
  with S1-mini before replying. Requires `api.provider: ollama`.
- `models.transcription` accepts a faster-whisper name (`small`, `medium`,
  `large-v3`), a local model path, a Hugging Face Whisper repo, a Qwen3-ASR
  checkpoint, or a transcribe.cpp GGUF repo (`org/model[:quant]`). Cohere
  Transcribe 2 uses `--style clean`; Canary requires `models.language`.
- `api`: local LLM endpoint. Ollama is required for transcript cleanup;
  `openai-compatible` works with `llama-server` when cleanup is disabled.

Recommended summarizer is `gemma3:4b`; use
`hf.co/LiquidAI/LFM3-1.7B-GGUF:Q5_K_M` on a 4 GB Raspberry Pi. Do not use T5
encoder-decoder models with Ollama; it does not call `llama_encode`.

## Noise Removal and Cleanup

`./run_install_deep_filter.sh` downloads the matching DeepFilterNet3 binary to
`bin/deep-filter` and verifies its SHA-256 checksum. The daemon looks at
`paths.deep_filter_binary`, then `bin/deep-filter`, then `PATH`. Set
`features.remove_background_noise: false` to skip the extra pass.

Transcript cleanup sends one raw completion to Ollama `/api/generate`;
`chat` endpoints do not work with S1-mini. S1-mini is trained on English and
can alter German numbers. Empty replies fall back to the raw transcript.

## Prompts

Prompts are Markdown files in [src/prompts/](src/prompts/).

- `summarization.md` expects `Sprache: <code>` on the first line and the text
  in `<text>...</text>`. Keep this envelope; small models translate the text
  without it.
- `transcription_postprocess.md` is the exact system prompt from the S1-mini
  model card. Changing it breaks the output.
- `normalization_control.md` sets `Styling`, `Structure`, and `Context` for
  S1-mini.

## WhatsApp Bridge

The daemon controls WhatsApp through a Node.js bridge using `whatsapp-web.js`
([src/integrations/wa-bridge.js](src/integrations/wa-bridge.js)). Version 1.34.8
or newer is required. Voice-message chats and transcript replies are kept
marked unread.

## Raspberry Pi

Tested on a Raspberry Pi 4 (Debian trixie, arm64). In addition to setup above:

1. For Cohere or Canary backends, build `transcribe-cli` from
   [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) and put
   it on `PATH`. Cohere Transcribe 2 needs version 0.6.0 or newer.
2. For `llama-server`, unpack a matching nightly build to `/opt/llama.cpp`,
   place the GGUF in `~/models/`, and use
   [services/llama-server.service](services/llama-server.service). Set
   `api.base_url` to `http://127.0.0.1:8080/v1` and `api.provider` to
   `openai-compatible`. Ollama is also supported.
3. Set `PUPPETEER_EXECUTABLE_PATH=/usr/bin/chromium` so Puppeteer uses the
   arm64 Chromium build.

Install the user unit:

```bash
mkdir -p ~/.config/systemd/user
cp services/whatsapp-transcriber.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now whatsapp-transcriber
journalctl --user-unit whatsapp-transcriber -f
```

## Project Layout

```
src/
  main.py              # Entry point and daemon
  config.py            # Config loader
  audio/               # Audio conversion, chunking, noise removal
  transcription.py     # ASR backends
  normalization.py     # Transcript cleanup
  summarization.py     # LLM summarization
  routing.py           # Whitelist/blacklist routing
  prompts/             # Markdown prompts
  integrations/        # WhatsApp bridge
services/              # systemd and launchd units
tests/                 # Python and Node tests
```

## Disclaimer and Privacy

This project drives WhatsApp through `whatsapp-web.js`, which automates
WhatsApp Web over an unofficial interface. It is not affiliated with or
endorsed by WhatsApp or Meta, and using it can lead to your number being
blocked. Use it at your own risk.

Audio files, transcripts, and model data stay on your machine. The only
network requests are the model downloads you trigger. `.wa-session/` contains
live WhatsApp session credentials; keep the directory private and never commit
it.

## License

MIT
