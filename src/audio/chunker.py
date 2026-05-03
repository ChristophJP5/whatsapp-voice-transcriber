import logging
import math
import subprocess
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

class AudioChunker:
    """
    Splits long audio files into chunks for processing.
    Uses ffmpeg to split at natural boundaries (via silence detection or fixed intervals).
    """
    
    def __init__(self, chunk_length_seconds: float = 300.0, overlap_seconds: float = 2.0):
        """
        Args:
            chunk_length_seconds: Maximum chunk length (default: 5min = 300s)
            overlap_seconds: Overlap between chunks to avoid cutting words
        """
        self.chunk_length = chunk_length_seconds
        self.overlap = overlap_seconds
    
    def get_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds."""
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
    
    def split(self, audio_path: str, output_dir: str) -> List[str]:
        """
        Split audio into chunks.
        
        Args:
            audio_path: Path to input audio file (should be wav)
            output_dir: Directory to save chunks
        
        Returns:
            List of chunk file paths in order
        """
        audio_path = Path(audio_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        duration = self.get_duration(str(audio_path))
        if duration <= self.chunk_length:
            logger.info(f"Audio {duration:.1f}s — no chunking needed")
            return [str(audio_path)]
        
        num_chunks = math.ceil(duration / self.chunk_length)
        logger.info(f"Splitting {duration:.1f}s audio into {num_chunks} chunks")
        
        chunks = []
        for i in range(num_chunks):
            start = i * self.chunk_length
            # For all chunks except first, add overlap
            if i > 0:
                start = max(0, start - self.overlap)
            
            end = min(duration, (i + 1) * self.chunk_length)
            chunk_duration = end - start
            
            chunk_path = output_dir / f"{audio_path.stem}_chunk_{i:03d}.wav"
            
            cmd = [
                "ffmpeg",
                "-i", str(audio_path),
                "-ss", str(start),
                "-t", str(chunk_duration),
                "-c", "copy",
                "-y",
                str(chunk_path),
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if result.returncode != 0:
                logger.error(f"Failed to create chunk {i}: {result.stderr}")
                continue
            
            chunks.append(str(chunk_path))
            logger.debug(f"Chunk {i}: {start:.1f}s - {end:.1f}s → {chunk_path}")
        
        logger.info(f"Created {len(chunks)} chunks")
        return chunks
    
    def cleanup(self, chunks: List[str]):
        """Remove chunk files."""
        for path in chunks:
            try:
                Path(path).unlink(missing_ok=True)
                logger.debug(f"Cleaned up chunk: {path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup {path}: {e}")
