import logging
import os
import time
from pathlib import Path
from typing import Optional, Tuple

from src.audio.chunker import AudioChunker

logger = logging.getLogger(__name__)

class WhisperTranscriber:
    def __init__(self, model_name: str = "large-v3", device: str = "auto", chunk_length_minutes: float = 5.0):
        self.model_name = model_name
        self.device = device
        self.chunker = AudioChunker(chunk_length_seconds=chunk_length_minutes * 60)
        self._model = None
        self._load_model()
    
    def _load_model(self):
        try:
            from faster_whisper import WhisperModel
            compute = "auto"
            if self.device == "cpu":
                compute = "int8"
            self._model = WhisperModel(self.model_name, device=self.device, compute_type=compute)
            logger.info(f"Loaded Whisper model: {self.model_name}")
        except ImportError:
            raise RuntimeError("faster-whisper not installed. Run: pip install faster-whisper")
    
    def transcribe(self, audio_path: str, max_audio_length_minutes: Optional[float] = None) -> Tuple[str, str]:
        if self._model is None:
            raise RuntimeError("Model not loaded")
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Check overall duration
        duration = self.chunker.get_duration(str(audio_path))
        if max_audio_length_minutes and duration > max_audio_length_minutes * 60:
            raise ValueError(f"Audio too long: {duration/60:.1f}min > {max_audio_length_minutes}min limit")
        
        # Split into chunks if needed
        chunks_dir = audio_path.parent / "chunks"
        chunks = self.chunker.split(str(audio_path), str(chunks_dir))
        
        logger.info(f"Transcribing {len(chunks)} chunk(s) from {audio_path}")
        start = time.time()
        
        all_text = []
        detected_language = None
        
        for i, chunk_path in enumerate(chunks):
            logger.debug(f"Transcribing chunk {i+1}/{len(chunks)}: {chunk_path}")
            
            segments, info = self._model.transcribe(
                chunk_path,
                beam_size=5,
                vad_filter=True,
                language=None,  # auto-detect
            )
            
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())
            
            chunk_text = " ".join(text_parts)
            all_text.append(chunk_text)
            
            if detected_language is None:
                detected_language = info.language or "unknown"
            
            logger.debug(f"Chunk {i+1} done: {len(chunk_text)} chars")
        
        # Concatenate chunks
        transcription = " ".join(all_text)
        
        # Cleanup chunks (only if we actually created them)
        if len(chunks) > 1:
            self.chunker.cleanup(chunks)
        
        elapsed = time.time() - start
        logger.info(f"Transcription done in {elapsed:.1f}s (lang: {detected_language}, {len(transcription)} chars)")
        
        return transcription, detected_language
