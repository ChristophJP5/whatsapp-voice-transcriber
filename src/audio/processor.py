import logging
import os
import subprocess
from pathlib import Path
from typing import Optional

from src.audio.denoiser import BackgroundNoiseRemover

logger = logging.getLogger(__name__)

class AudioProcessor:
    def __init__(
        self,
        temp_dir: str = "./temp",
        deep_filter_binary: Optional[str] = None,
        remove_background_noise: bool = True,
    ):
        assert temp_dir, "Temp directory must be set"

        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        self._noise_remover = None
        if remove_background_noise:
            self._noise_remover = BackgroundNoiseRemover(
                output_dir=str(self.temp_dir / "denoised"),
                binary=deep_filter_binary,
            )
        else:
            logger.info("Background noise removal disabled by config")
    
    def convert_to_wav(self, input_path: str) -> str:
        source_path = Path(input_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Audio not found: {source_path}")
        
        out_path = self.temp_dir / f"{source_path.stem}.wav"
        
        # Use ffmpeg to convert to 16kHz mono wav (Whisper optimal)
        cmd = [
            "ffmpeg",
            "-i", str(source_path),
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

    def remove_background_noise(self, wav_path: str) -> str:
        """Removes noise in place and returns the path to transcribe.

        The denoised file replaces the converted one so chunking, transcription
        and cleanup all keep working on a single path.
        """
        assert wav_path, "WAV path must be set"
        if self._noise_remover is None or not self._noise_remover.available:
            return wav_path

        denoised_path = self._noise_remover.remove(wav_path)
        if denoised_path == wav_path:
            return wav_path

        if Path(denoised_path).stat().st_size == 0:
            logger.warning("Denoised audio is empty; transcribing the raw audio")
            self._remove_quietly(denoised_path)
            return wav_path

        os.replace(denoised_path, wav_path)
        self._remove_empty_dir(Path(denoised_path).parent)
        return wav_path

    def _remove_quietly(self, path: str) -> None:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError as exc:
            logger.debug(f"Could not remove {path}: {exc}")

    def _remove_empty_dir(self, path: Path) -> None:
        try:
            path.rmdir()
        except OSError:
            # Not empty or already gone; the temp dir is cleaned elsewhere.
            return
    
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
