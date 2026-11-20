import argparse
import logging
import signal
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config
from src.transcription import WhisperTranscriber
from src.summarization import Summarizer
from src.routing import Router
from src.audio.processor import AudioProcessor
from src.retry import RetryableTranscriber, RetryableSummarizer
from src.integrations.whatsapp_bridge import WhatsAppBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("main")


def build_router(config: Config) -> Router:
    return Router(
        config={
            **config.routing,
            "send_to_self": config.send_to_self,
            "whitelist_overrides_blacklist": config.behavior.get(
                "whitelist_overrides_blacklist", True
            ),
        },
        own_number=config.phone_number,
    )

class DaemonApp:
    def __init__(self, config: Config):
        self.config = config
        config.ensure_paths()
        
        self.audio_proc = AudioProcessor(config.paths.get("temp_dir", "./temp"))
        self.transcriber = RetryableTranscriber(
            WhisperTranscriber(
                model_name=config.models.get("transcription", "large-v3"),
                chunk_length_minutes=config.behavior.get("chunk_length_minutes", 5.0),
            ),
            max_attempts=config.behavior.get("retry_attempts", 3),
        )
        self.summarizer = RetryableSummarizer(
            Summarizer(
                api_base=config.api.get("base_url", "http://localhost:11434/v1"),
                api_key=config.api.get("api_key", ""),
                model=config.api.get("model", config.models.get("summarization", "llama3")),
                prompt=config.get_prompt("summarization"),
                provider=config.api.get("provider", "openai-compatible"),
                keep_alive=config.api.get("keep_alive"),
            ),
            max_attempts=config.behavior.get("retry_attempts", 3),
        )
        self.normalizer = RetryableSummarizer(
            Summarizer(
                api_base=config.api.get("base_url", "http://localhost:11434/v1"),
                api_key=config.api.get("api_key", ""),
                model=config.models.get("normalization", config.models.get("postprocessing", "hf.co/superwhisper/s1-mini-GGUF:Q4_K_M")),
                prompt="",
                provider=config.api.get("provider", "openai-compatible"),
                keep_alive=config.api.get("keep_alive"),
            ),
            max_attempts=config.behavior.get("retry_attempts", 3),
        )
        logger.info(f"PROMPT: {config.get_prompt('summarization')}")
        self.router = build_router(config)
        
        self.bridge: WhatsAppBridge = None
        self._shutdown = False
        self._pending_jobs = 0
    
    def _build_response(self, transcription: str, summary: str, voice_desc: str = None) -> str:
        parts = ["Zusammenfassung:", summary]
        
        if voice_desc:
            parts += ["", "---", "Stimmungsanalyse:", voice_desc]
        
        parts += ["", "---", "","Transkription:", transcription]
        parts += ["", "---", "","Lokal DSGVO konform auf meinem MacBook transkribiert und zusammengesetzt ;)"]
        
        return "\n".join(parts)
    
    def _resolve_normalizer(self):
        for attr in ("normalizer", "postprocessor", "post_processor", "text_normalizer", "normaliser"):
            obj = getattr(self, attr, None)
            if obj is None:
                continue
            for method_name in ("normalize", "normalize_transcription", "postprocess", "post_process", "clean", "process", "run"):
                if callable(getattr(obj, method_name, None)):
                    return obj, method_name
        return None, None

    def _normalize_transcription(self, transcription: str) -> str:
        obj, method_name = self._resolve_normalizer()
        if obj is None:
            return transcription
        try:
            result = getattr(obj, method_name)(transcription)
        except TypeError:
            try:
                result = getattr(obj, method_name)(transcription, "de")
            except Exception:
                result = transcription
        except Exception:
            result = transcription
        if result is None:
            return transcription
        return result

    def _on_voice_message(self, audio_path: str, chat_id: str, sender: str = None):
        """Callback for incoming voice messages from WhatsApp."""
        sender = sender or chat_id
        self._pending_jobs += 1
        
        try:
            logger.info(f"[{self._pending_jobs}] Processing voice from {sender} in chat {chat_id}")
            
            # 1. Convert audio
            wav_path = self.audio_proc.convert_to_wav(audio_path)
            
            # 2. Check duration
            duration = self.audio_proc.get_duration(wav_path)
            max_minutes = self.config.behavior.get("max_audio_length_minutes", 10)
            
            if duration > max_minutes * 60:
                msg = f"Audio zu lang ({duration/60:.1f} Min). Maximum: {max_minutes} Min."
                self._send_reply(chat_id, msg)
                self.audio_proc.cleanup(wav_path)
                return
            
            # 3. Transcribe
            transcription, language = self.transcriber.transcribe(
                wav_path, 
                max_audio_length_minutes=max_minutes,
            )
            self.transcriber.unload()
            
            if not transcription.strip():
                self._send_reply(chat_id, "Keine Sprache erkannt.")
                self.audio_proc.cleanup(wav_path)
                return

            # 3b. Normalize transcription (S1-mini) directly after transcription
            transcription = self._normalize_transcription(transcription)

            # 4. Summarize
            summary = self.summarizer.summarize(transcription, language)
            
            # 5. Optional: voice description
            voice_desc = None
            if self.config.features.get("describe_voice", False):
                voice_desc = self.summarizer.describe_voice(
                    transcription, language,
                    self.config.get_prompt("voice_description")
                )
            
            # 6. Build response
            response = self._build_response(transcription, summary, voice_desc)
            
            # 7. Route and send
            destination = self.router.resolve_destination(sender, source_chat=chat_id)
            self._send_reply(destination, response)
            
            # 8. Cleanup
            self.audio_proc.cleanup(wav_path)
            if Path(audio_path).exists() and audio_path != wav_path:
                self.audio_proc.cleanup(audio_path)
            
            logger.info(f"[{self._pending_jobs}] Done processing from {sender} in chat {chat_id}")
        
        except Exception as e:
            logger.error(f"[{self._pending_jobs}] Processing failed: {e}", exc_info=True)
            try:
                self._send_reply(self.config.phone_number, f"Fehler bei Verarbeitung von {sender}: {e}")
            except Exception:
                pass
        
        finally:
            self._pending_jobs -= 1
    
    def _send_reply(self, destination: str, message: str):
        """Send reply via WhatsApp bridge."""
        if self.bridge and self.bridge.is_ready():
            if "@" not in destination:
                destination = f"{destination}@c.us"
            success = self.bridge.send_message(destination, message)
            if not success:
                logger.error(f"Failed to send message to {destination}")
        else:
            logger.error("Bridge not ready, cannot send reply")
    
    def _on_qr(self, qr: str):
        banner = "=" * 60
        print(banner)
        print("SCAN QR CODE WITH WHATSAPP MOBILE APP")
        print("Settings -> Linked Devices -> Link a Device")
        print(banner)
        if qr:
            print(qr)
        sys.stdout.flush()
    
    def _on_ready(self):
        logger.info("=" * 60)
        logger.info("DAEMON READY — Listening for voice messages")
        logger.info("=" * 60)
    
    def _signal_handler(self, signum, frame):
        logger.info(f"Received signal {signum}, shutting down...")
        self._shutdown = True
        if self.bridge:
            self.bridge.stop()
        sys.exit(0)
    
    def run(self):
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.bridge = WhatsAppBridge(
            temp_dir=self.config.paths.get("temp_dir", "./temp"),
            session_dir="./.wa-session",
            on_voice_message=self._on_voice_message,
            on_qr=self._on_qr,
            on_ready=self._on_ready,
        )
        
        try:
            self.bridge.start()
        except RuntimeError as exc:
            logger.error(str(exc))
            return 1
        
        logger.info("Waiting for WhatsApp authentication...")
        if not self.bridge.wait_for_ready(timeout=120):
            logger.error("Timeout waiting for WhatsApp ready state")
            self.bridge.stop()
            return 1
        
        logger.info("Daemon running. Press Ctrl+C to stop.")
        
        while not self._shutdown:
            time.sleep(1)
        
        return 0

def process_single(config: Config, audio_path: str, sender: str):
    """Process a single audio file (CLI demo mode)."""
    config.ensure_paths()
    
    audio_proc = AudioProcessor(config.paths.get("temp_dir", "./temp"))
    transcriber = RetryableTranscriber(
        WhisperTranscriber(
            model_name=config.models.get("transcription", "large-v3"),
            chunk_length_minutes=config.behavior.get("chunk_length_minutes", 5.0),
        ),
        max_attempts=config.behavior.get("retry_attempts", 3),
    )
    summarizer = RetryableSummarizer(
        Summarizer(
            api_base=config.api.get("base_url", "http://localhost:11434/v1"),
            api_key=config.api.get("api_key", ""),
            model=config.api.get("model", config.models.get("summarization", "llama3")),
            prompt=config.get_prompt("summarization"),
            provider=config.api.get("provider", "openai-compatible"),
            keep_alive=config.api.get("keep_alive"),
        ),
        max_attempts=config.behavior.get("retry_attempts", 3),
    )
    normalizer = RetryableSummarizer(
        Summarizer(
            api_base=config.api.get("base_url", "http://localhost:11434/v1"),
            api_key=config.api.get("api_key", ""),
            model=config.models.get("normalization", config.models.get("postprocessing", "hf.co/superwhisper/s1-mini-GGUF:Q4_K_M")),
            prompt="",
            provider=config.api.get("provider", "openai-compatible"),
            keep_alive=config.api.get("keep_alive"),
        ),
        max_attempts=config.behavior.get("retry_attempts", 3),
    )
    router = build_router(config)
    
    try:
        wav_path = audio_proc.convert_to_wav(audio_path)
        duration = audio_proc.get_duration(wav_path)
        
        max_minutes = config.behavior.get("max_audio_length_minutes", 10)
        if duration > max_minutes * 60:
            print(f"Audio zu lang ({duration/60:.1f} Min). Maximum: {max_minutes} Min.")
            return
        
        transcription, language = transcriber.transcribe(wav_path, max_audio_length_minutes=max_minutes)
        transcriber.unload()
        
        if not transcription.strip():
            print("Keine Sprache erkannt.")
            return

        transcription = normalizer.normalize(transcription) if hasattr(normalizer, "normalize") else transcription
        if not transcription:
            transcription = transcription or ""

        summary = summarizer.summarize(transcription, language)
        
        voice_desc = None
        if config.features.get("describe_voice", False):
            voice_desc = summarizer.describe_voice(
                transcription, language,
                config.get_prompt("voice_description")
            )
        
        parts = ["Zusammenfassung:", summary]
        if voice_desc:
            parts += ["", "---","", "Stimmungsanalyse:", voice_desc]
        parts += ["", "---", "Transkription:", transcription]
        parts += ["", "---", "","Lokal DSGVO konform auf meinem MacBook transkribiert und zusammengesetzt ;)"]
        
        destination = router.resolve_destination(sender)
        
        print("=" * 60)
        print(f"Sender: {sender}")
        print(f"Destination: {destination}")
        print(f"Language: {language}")
        print(f"Duration: {duration:.1f}s")
        print("=" * 60)
        print("\n".join(parts))
        print("=" * 60)
        print("[MOCK SEND to {}]".format(destination))
        
        audio_proc.cleanup(wav_path)
    
    except Exception as e:
        logger.error(f"Processing failed: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WhatsApp Voice Message Transcriber")
    parser.add_argument("--daemon", action="store_true", help="Run in daemon mode (requires WhatsApp)")
    parser.add_argument("--audio", help="Path to audio file (single-file mode)")
    parser.add_argument("--sender", default="+49111111111", help="Sender phone number")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()
    
    try:
        config = Config.from_yaml(args.config)
    except FileNotFoundError:
        print(f"Config not found: {args.config}")
        print("Copy config.example.yaml to config.yaml and edit it.")
        sys.exit(1)
    
    if args.daemon:
        app = DaemonApp(config)
        sys.exit(app.run())
    elif args.audio:
        process_single(config, args.audio, args.sender)
    else:
        print("Usage:")
        print("  python -m src.main --daemon              # Run daemon")
        print("  python -m src.main --audio file.ogg      # Process single file")
        print("  python -m src.main --audio file.ogg --sender +49176...")
        sys.exit(1)
