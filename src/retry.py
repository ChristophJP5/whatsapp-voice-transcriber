import logging
import time
from functools import wraps
from typing import Callable, Optional, Type

logger = logging.getLogger(__name__)

def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
    on_retry: Optional[Callable] = None,
):
    """
    Retry decorator with exponential backoff.
    
    Args:
        max_attempts: Maximum number of attempts
        delay: Initial delay between retries (seconds)
        backoff: Multiplier for delay after each failure
        exceptions: Tuple of exception types to catch
        on_retry: Optional callback(attempt, exception) called on each retry
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts:
                        logger.error(f"{func.__name__} failed after {max_attempts} attempts: {e}")
                        raise
                    
                    logger.warning(f"{func.__name__} attempt {attempt}/{max_attempts} failed: {e}. Retrying in {current_delay:.1f}s...")
                    
                    if on_retry:
                        try:
                            on_retry(attempt, e)
                        except Exception:
                            pass
                    
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            # Should never reach here
            raise RuntimeError("Unexpected end of retry loop")
        
        return wrapper
    return decorator

class RetryableTranscriber:
    """Wrapper around transcriber with retry logic."""
    
    def __init__(self, transcriber, max_attempts: int = 3):
        self.transcriber = transcriber
        self.max_attempts = max_attempts
    
    def transcribe(self, audio_path: str, max_audio_length_minutes: Optional[float] = None):
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self.transcriber.transcribe(audio_path, max_audio_length_minutes)
            except Exception as e:
                if attempt == self.max_attempts:
                    logger.error(f"Transcription failed after {self.max_attempts} attempts: {e}")
                    raise
                delay = 2.0 ** (attempt - 1)
                logger.warning(f"Transcription attempt {attempt} failed: {e}. Retrying in {delay:.1f}s...")
                time.sleep(delay)

    def unload(self):
        unload = getattr(self.transcriber, "unload", None)
        if callable(unload):
            unload()

class RetryableSummarizer:
    """Wrapper around summarizer with retry logic."""
    
    def __init__(self, summarizer, max_attempts: int = 3):
        self.summarizer = summarizer
        self.max_attempts = max_attempts
    
    def summarize(self, transcription: str, language: str):
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self.summarizer.summarize(transcription, language)
            except Exception as e:
                if attempt == self.max_attempts:
                    logger.error(f"Summarization failed after {self.max_attempts} attempts: {e}")
                    raise
                delay = 2.0 ** (attempt - 1)
                logger.warning(f"Summarization attempt {attempt} failed: {e}. Retrying in {delay:.1f}s...")
                time.sleep(delay)
    
    def describe_voice(self, transcription: str, language: str, prompt: str):
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self.summarizer.describe_voice(transcription, language, prompt)
            except Exception as e:
                if attempt == self.max_attempts:
                    logger.error(f"Voice description failed after {self.max_attempts} attempts: {e}")
                    return None
                delay = 2.0 ** (attempt - 1)
                logger.warning(f"Voice description attempt {attempt} failed: {e}. Retrying in {delay:.1f}s...")
                time.sleep(delay)


    def normalize(self, transcription: str, *args, **kwargs):
        for attempt in range(1, self.max_attempts + 1):
            try:
                method = getattr(self.summarizer, "normalize", None)
                if callable(method):
                    return method(transcription, *args, **kwargs)
                for name in ("normalize_transcription", "postprocess", "post_process"):
                    method = getattr(self.summarizer, name, None)
                    if callable(method):
                        return method(transcription, *args, **kwargs)
                return transcription
            except Exception as e:
                if attempt == self.max_attempts:
                    logger.error(f"Normalization failed after {self.max_attempts} attempts: {e}")
                    return transcription
                delay = 2.0 ** (attempt - 1)
                logger.warning(f"Normalization attempt {attempt}/{self.max_attempts} failed: {e}. Retrying in {delay:.1f}s...")
                time.sleep(delay)

    def normalize_transcription(self, transcription: str, *args, **kwargs):
        return self.normalize(transcription, *args, **kwargs)

    def postprocess(self, transcription: str, *args, **kwargs):
        return self.normalize(transcription, *args, **kwargs)

    def post_process(self, transcription: str, *args, **kwargs):
        return self.normalize(transcription, *args, **kwargs)


RetryableNormalizer = RetryableSummarizer
RetryablePostProcessor = RetryableSummarizer
