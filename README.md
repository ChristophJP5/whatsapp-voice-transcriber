# WhatsApp Voice Message Transcription & Summary Tool

Local tool (macOS and Linux, including Raspberry Pi) that automatically transcribes incoming WhatsApp voice messages and replies with a structured summary + full transcription.

## Features

- 🎙️ **Transcription**: faster-whisper aliases, Hugging Face Whisper repos, or Qwen3-ASR models such as Qwen/Qwen3-ASR-0.6B
- 🔊 **Noise removal**: DeepFilterNet3 cleans background noise before transcription
- 📝 **Summarization**: Configurable LLM (local or API)
- 🔒 **Privacy-first**: Local processing where possible
- 🚦 **Smart Routing**: Whitelist/blacklist controls
- ⚙️ **Config-driven**: YAML config + Markdown prompts

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt
npm install
./run_install_deep_filter.sh   # DeepFilterNet3 binary, model included

# Configure
cp config.example.yaml config.yaml
# Edit config.yaml with your settings

# Run
python -m src.main
```

## Requirements

- macOS or Linux (Raspberry Pi supported)
- DeepFilterNet3 binary from `./run_install_deep_filter.sh` (optional, see below)
- For WhatsApp integration options
- Python 3.10+
- Node.js 20+ for the WhatsApp Web bridge
- Whisper model files (auto-downloaded on first run)
- For Hugging Face Whisper repos: transformers + torch
- For Qwen3-ASR models: qwen-asr

## Summarization Model

`gemma3:4b` is the recommended default. Measured on ten real German WhatsApp
transcripts with the shipped prompt at `temperature=0`, three to five uncached
runs per case, scored on required facts, invented claims and meta phrasing:

| Model | Score | Resident | Avg latency |
|---|---|---|---|
| `gemma3:4b` | 27/30 | 3.2 GB | 1.8 s |
| `gemma3:4b-it-qat` | 27/30 | 3.2 GB | 2.2 s |
| `hf.co/LiquidAI/LFM3-1.7B-GGUF:Q5_K_M` | 24/30 | 1.8 GB | 3.8 s |
| `qwen3:1.7b` | 24/30 | 5.9 GB | 1.0 s |
| `hf.co/unsloth/gemma-3-1b-it-GGUF:UD-Q6_K_XL` | 21/30 | 1.2 GB | 0.6 s |
| `qwen2.5:1.5b-instruct` | 21/30 | 2.1 GB | 0.7 s |
| `gemma3:270m` | 12/30 | 0.3 GB | 0.6 s |

A Raspberry Pi 4 has 3.8 GB total, so the 4B does not fit there. Use
`hf.co/LiquidAI/LFM3-1.7B-GGUF:Q5_K_M` on the Pi; it stays under the budget and
keeps most of the quality.

Do not use encoder-decoder models such as T5. Ollama never calls
`llama_encode`, so any `t5`/`mt5` GGUF decodes against an empty cross-attention
state and emits repeated punctuation. T5 v1.1 checkpoints are also base models
pretrained on `c4`, not instruction-following summarizers. `llama-cli` aborts
with `GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first")`
when given one.

## Memory Notes

`api.provider: ollama` keeps the summarizer model resident between messages. To
unload it after each response, set `api.keep_alive: "0s"` in
[config.example.yaml](config.example.yaml). The OpenAI-compatible provider
(`llama-server`) has no equivalent knob: the server holds the model for as long
as it runs, so stop the unit to free the memory.

## Summarizer Sampling on llama-server

`/v1/chat/completions` on `llama-server` samples by default: `temperature: 0.0`
in the request body is ignored, and the server's own `top_k: 40`, `top_p: 0.95`
and `min_p: 0.05` still apply. To get a deterministic summary, pass
`chat_template_kwargs: {"top_k": 1}` or set the flags on the server. The shipped
[services/llama-server.service](services/llama-server.service) also sets
`--repeat-penalty 1.1`: the default of `1.0` disables the penalty, and a 1B model
then drops clauses that fall outside `repeat_last_n = 64` tokens.

## WhatsApp Bridge

This is mainly a Python project, but the WhatsApp Web integration runs through a small Node.js bridge in [src/integrations/wa-bridge.js](src/integrations/wa-bridge.js). That bridge uses `whatsapp-web.js` because there is no maintained pure-Python equivalent for WhatsApp Web sessions.

If startup fails with `Cannot find module 'whatsapp-web.js'`, the Python daemon is fine but the Node dependencies are missing. Run `npm install` in the project root and start the daemon again. The QR code is printed directly in the CLI once the bridge emits it.

`whatsapp-web.js` must be 1.34.8 or newer. The July 2026 WhatsApp Web update
renamed the internal serialized message id from `id._serialized` to `id.$1`.
Older versions pass `undefined` into the media download and every voice note
fails with the opaque `Bridge error: {'error': 'r'}`.

Voice-message chats are marked unread after the audio is downloaded, and
transcript replies are sent with `sendSeen: false` and then mark their chat
unread again. This keeps both the original voice message and the transcript
highlighted as unread in WhatsApp. If marking unread fails, the transcript is
still delivered and the bridge logs the failure as a status event.

## Transcription Models

The `models.transcription` value accepts:

- built-in faster-whisper model names like `small`, `medium`, `large-v3`
- a local converted Whisper model path
- a Hugging Face Whisper repository like `primeline/whisper-large-v3-german`
- a Qwen3-ASR checkpoint like `Qwen/Qwen3-ASR-0.6B`
- a transcribe.cpp GGUF repository like `handy-computer/cohere-transcribe-2.0-nano-gguf`
  or `handy-computer/canary-180m-flash-gguf`, optionally with a quant suffix
  like `handy-computer/cohere-transcribe-2.0-nano-gguf:Q8_0` (default without
  suffix: `Q4_K_M`)

Cohere Transcribe 2 models run with `--style clean`, which removes fillers and
repetitions instead of emitting the CLI's default verbatim transcript. Canary
models do not receive the flag because `transcribe-cli` only supports it for
the Cohere family.

## Prompts

Every prompt lives in [src/prompts/](src/prompts/), one file per prompt.

### Summarization

`summarization.md` is a German prompt that works in any language, because the
input carries the language on its first line. The caller sends the text in a
fixed envelope:

```
Sprache: de
<text>Das ist ein Test.</text>
```

The prompt rules refer to that language line. Small models translate the text
when the language is not stated, so the envelope is part of the contract and not
decoration. Keep it when you edit a prompt.

The prompt asks for JSON, and `Summarizer` unwraps `{"zusammenfassung": "..."}`
or `{"text": "..."}` before returning. This keeps one contract that works for a
plain instruct model and for an extraction fine-tune such as
`LFM2-1.2B-Extract`, which answers only in JSON. A prose reply passes through
unchanged.

Summarization runs at `temperature=0`. The 1–2 B models drift at higher
temperatures: the same input then returns a different sentence on each run.

### Transcription normalization

Normalization uses S1-mini, which is not a chat model. It takes two files and a
fixed wire format:

- `transcription_postprocess.md` is the exact system prompt from the model card.
  Its wording is part of the training contract; changing it makes the model
  hallucinate or return nothing.
- `normalization_control.md` is the control line
  `[Styling: semi-formal] [Structure: prose] [Context: general]`. `Styling`
  accepts `casual`, `semi-casual`, `semi-formal` and `formal`; `Structure`
  accepts `prose` and `lists`; `Context` accepts `general` and `email`.

`TranscriptNormalizer` sends those parts as one raw completion to
`/api/generate`. Ollama's chat templates cannot drive this model: they never
emit the empty think block the model was trained on, and without it S1 answers
with a stop token at once. That failure looks like a one-token reply, not like
an error, so the prompt is assembled by hand.

Normalization therefore needs `api.provider: ollama`. With any other provider
the daemon refuses to start the cleanup pass and tells you to disable it.

S1-mini is trained on English only. It removes fillers and fixes punctuation in
German transcripts, but it also mangles German numbers and occasionally joins
words across a filler, so read a few outputs before you rely on it.

An empty reply means the input was nothing but filler, or the prompt format was
rejected. Both retry and then fall back to the raw transcript, so a message is
never lost to the cleanup pass.

## Background Noise Removal

`features.remove_background_noise` (default `true`) runs
[DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) on the converted
WAV before transcription. It is open source (MIT/Apache-2.0) and runs fully
offline: the release binary carries the model.

```bash
./run_install_deep_filter.sh
```

The script picks the right build for macOS arm64/x86_64 and Linux
arm64/armv7/x86_64 and writes it to `bin/deep-filter`. The daemon looks for
`paths.deep_filter_binary`, then `bin/deep-filter`, then `deep-filter` on
`PATH`.

```yaml
features:
  remove_background_noise: true

paths:
  deep_filter_binary: ""   # optional explicit path
```

Noise removal is an enhancement, not a requirement. When the binary is missing
or fails, the raw audio is transcribed and the log states why. On a ten-second
WhatsApp voice note the noise floor dropped by 27 dB while speech dropped by
only 2.6 dB, and the pass took 0.4 s.

Set the flag to `false` to skip the extra pass on a Raspberry Pi where CPU time
matters more than a clean signal.

## Transcription Normalization

`features.normalize_transcription` (default `true`) controls the cleanup pass
between transcription and the WhatsApp reply. It sends the raw transcript
through S1-mini and posts the cleaned text. Set it to `false` to post the raw
transcript and save one model call per message.

```yaml
features:
  normalize_transcription: false
```

`api.keep_alive` also applies to S1-mini. Leave it set (for example `"5m"`) so
the 484 MB model stays loaded after a transcription; an unset value unloads it
immediately and the next message pays the load time again.

```yaml
models:
  normalization: "hf.co/superwhisper/s1-mini-GGUF:Q4_K_M"

api:
  provider: "ollama"
  keep_alive: "5m"
```

## Raspberry Pi Setup

The daemon runs on a Raspberry Pi 4 (Debian trixie, arm64). These are the steps
that were needed there:

1. Python and Node dependencies:
   `python3 -m venv venv && venv/bin/pip install -r requirements.txt && npm install`
2. transcribe.cpp for the Canary and Cohere backends: build `transcribe-cli`
   from [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) and
   put the binary on `PATH`.
3. Summarization runs on `llama-server` from llama.cpp. The v1.0.0 release page
   ships no binaries; its `nightly-tag.txt` names the matching nightly build, so
   download `llama-<nightly>-bin-ubuntu-arm64.tar.gz` from that nightly tag and
   unpack it to `/opt/llama.cpp`. Take the GGUF out of any Ollama store into
   `~/models/`, then start [services/llama-server.service](services/llama-server.service).
   Point `api.base_url` at `http://127.0.0.1:8080/v1` and set
   `api.provider: openai-compatible`. Ollama remains an option for a host that
   already runs it (`ollama pull hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M` for a
   3.8 GB Pi).
4. Chromium: the puppeteer download is x86-64, so set
   `PUPPETEER_EXECUTABLE_PATH=/usr/bin/chromium` for the arm64 build.
5. Cohere Transcribe 2 Nano needs transcribe.cpp 0.6.0 or newer, which added
   the `cohere_v2` family. Its sibling Canary has no language detection, so
   `models.language` must be set.

The user unit in [services/whatsapp-transcriber.service](services/whatsapp-transcriber.service)
starts the daemon after login and on boot with linger enabled:

```bash
mkdir -p ~/.config/systemd/user
cp services/whatsapp-transcriber.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now whatsapp-transcriber
journalctl --user-unit whatsapp-transcriber -f   # shows the QR code
```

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
