import logging
import sys
import time
from pathlib import Path

from src.config import Config
from src.transcription import WhisperTranscriber
from src.summarization import Summarizer
from src.routing import Router
from src.audio.processor import AudioProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("main")

class VoiceMessageProcessor:
    def __init__(self, config: Config):
        self.config = config
        config.ensure_paths()
        
        self.audio_proc = AudioProcessor(config.paths.get("temp_dir", "./temp"))
        self.transcriber = WhisperTranscriber(model_name=config.models.get("transcription", "large-v3"))
        self.summarizer = Summarizer(
            api_base=config.api.get("base_url", "http://localhost:11434/v1"),
            api_key=config.api.get("api_key", ""),
            model=config.api.get("model", config.models.get("summarization", "llama3")),
            prompt=config.get_prompt("summarization"),
        )
        self.router = Router(
            config=config.__dict__["routing"],
            own_number=config.phone_number,
        )
    
    def process(self, audio_path: str, sender: str) -> str:
        logger.info(f"Processing voice from {sender}: {audio_path}")
        
        # 1. Convert audio
        wav_path = self.audio_proc.convert_to_wav(audio_path)
        
        # 2. Check duration
        duration = self.audio_proc.get_duration(wav_path)
        max_minutes = self.config.behavior.get("max_audio_length_minutes", 10)
        if duration > max_minutes * 60:
            logger.warning(f"Audio too long: {duration:.0f}s > {max_minutes}min")
            return f"Audio zu lang ({duration/60:.1f} Min). Maximum: {max_minutes} Min."
        
        # 3. Transcribe
        transcription, language = self.transcriber.transcribe(wav_path)
        
        if not transcription.strip():
            return "Keine Sprache erkannt."
        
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
        parts = ["Zusammenfassung:", summary]
        
        if voice_desc:
            parts += ["", "---", "Stimmungsanalyse:", voice_desc]
        
        parts += ["", "---", "Transkription:", transcription]
        
        response = "\n".join(parts)
        
        # 7. Determine destination
        destination = self.router.resolve_destination(sender)
        
        logger.info(f"Reply destination: {destination}")
        
        # 8. Cleanup
        self.audio_proc.cleanup(wav_path)
        
        return response
    
    def send_reply(self, destination: str, message: str):
        # TODO: Implement WhatsApp sending
        logger.info(f"[MOCK SEND to {destination}]:\n{message}")

if __name__ == "__main__":
    config = Config.from_yaml("config.yaml")
    processor = VoiceMessageProcessor(config)
    
    # Demo mode — process a single file if provided
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", help="Path to audio file")
    parser.add_argument("--sender", default="+49111111111", help="Sender phone number")
    args = parser.parse_args()
    
    if args.audio:
        result = processor.process(args.audio, args.sender)
        print(result)
    else:
        print("Usage: python src/main.py --audio <file> [--sender <number>]")
        print("\nNo --audio provided. Set up WhatsApp integration for automatic mode.")
