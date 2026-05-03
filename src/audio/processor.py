import logging
import os
import tempfile
import subprocess
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)

class AudioProcessor:
    def __init__(self, temp_dir: str = "./temp"):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
    
    def convert_to_wav(self, input_path: str) -> str:
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Audio not found: {input_path}")
        
        out_path = self.temp_dir / f"{input_path.stem}.wav"
        
        # Use ffmpeg to convert to 16kHz mono wav (Whisper optimal)
        cmd = [
            "ffmpeg",
            "-i", str(input_path),
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            "-y",
            str(out_path),
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {result.stderr}")
            logger.info(f"Converted to {out_path}")
            return str(out_path)
        except FileNotFoundError:
            raise RuntimeError("ffmpeg not found. Install via: brew install ffmpeg")
    
    def get_duration(self, audio_path: str) -> float:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return 0.0
        try:
            return float(result.stdout.strip())
        except ValueError:
            return 0.0
    
    def cleanup(self, path: str):
        try:
            Path(path).unlink(missing_ok=True)
            logger.debug(f"Cleaned up {path}")
        except Exception as e:
            logger.warning(f"Cleanup failed for {path}: {e}")
