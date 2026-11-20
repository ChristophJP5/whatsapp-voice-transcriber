import logging
from typing import Optional

import openai
import requests

logger = logging.getLogger(__name__)

class Summarizer:
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        prompt: str,
        provider: str = "openai-compatible",
        keep_alive: Optional[str] = None,
    ):
        self.api_base = api_base.rstrip("/")
        self.provider = provider
        self.keep_alive = keep_alive
        self.client = None
        if self.provider != "ollama":
            self.client = openai.OpenAI(base_url=self.api_base, api_key=api_key or "no-key")
        self.model = model
        self.prompt = prompt

    def _ollama_chat_url(self) -> str:
        if self.api_base.endswith("/v1"):
            return f"{self.api_base[:-3]}/api/chat"
        if self.api_base.endswith("/api"):
            return f"{self.api_base}/chat"
        if self.api_base.endswith("/api/chat"):
            return self.api_base
        return f"{self.api_base}/api/chat"

    def _create_chat_completion(self, messages: list, temperature: float = 0.2, top_k: int = None, repeat_penalty: float = None):
        if self.provider == "ollama":
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
            }
            if self.keep_alive is not None:
                payload["keep_alive"] = self.keep_alive

            options = {}
            if temperature is not None:
                options["temperature"] = temperature
            if top_k is not None:
                options["top_k"] = top_k
            if repeat_penalty is not None:
                options["repeat_penalty"] = repeat_penalty
            if options:
                payload["options"] = options

            response = requests.post(self._ollama_chat_url(), json=payload, timeout=600)
            response.raise_for_status()
            payload = response.json()
            message = payload.get("message") or {}
            content = (message.get("content") or "").strip()
            if not content:
                raise RuntimeError("Ollama returned an empty response")
            return content

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if top_k is not None:
            kwargs["top_k"] = top_k
        if repeat_penalty is not None:
            kwargs["repeat_penalty"] = repeat_penalty

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content.strip()
    
    def summarize(self, transcription: str, language: str = "de") -> str:
        system_msg = self.prompt or "Fasse den folgenden Text prägnant zusammen."
        user_msg = f"{transcription}"
        
        logger.info(f"Summarizing via {self.model} ({language})")
        
        try:
            summary = self._create_chat_completion(
                [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                top_k=50,
                repeat_penalty=1.1,
            )
            logger.info("Summarization done")
            return summary
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            raise
    
    def describe_voice(self, transcription: str, language: str, prompt: str) -> Optional[str]:
        if not prompt:
            return None
        
        user_msg = f"Sprache: {language}\n\nTranskription:\n{transcription}"
        
        try:
            return self._create_chat_completion(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": user_msg},
                ]
            )
        except Exception as e:
            logger.error(f"Voice description failed: {e}")
            return None

    def normalize(self, transcription: str, styling: str = "semi-formal", structure: str = "prose", context: str = "general") -> Optional[str]:
        system_msg = (
            "You are a text normalizer for speech-to-text transcripts. The input begins with a control line "
            "specifying the styling, structure, and context settings; clean the transcript to match those "
            "settings and output only the cleaned text."
        )
        user_msg = f"[Styling: {styling}] [Structure: {structure}] [Context: {context}]\n{transcription}"

        try:
            return self._create_chat_completion(
                [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
            )
        except Exception as e:
            logger.error(f"Transcription normalization failed: {e}")
            return transcription

    # Backwards/alternative names
    def normalize_transcription(self, transcription: str, *args, **kwargs):
        return self.normalize(transcription, *args, **kwargs)

    def postprocess(self, transcription: str, *args, **kwargs):
        return self.normalize(transcription, *args, **kwargs)

    def post_process(self, transcription: str, *args, **kwargs):
        return self.normalize(transcription, *args, **kwargs)


class TextNormalizer(Summarizer):
    """S1-mini backed text normalizer (subclass of Summarizer)."""

    def normalize(self, transcription: str, styling: str = "semi-formal", structure: str = "prose", context: str = "general") -> Optional[str]:
        return super().normalize(transcription, styling=styling, structure=structure, context=context)


# Aliases for compatibility with various naming conventions
Normalizer = TextNormalizer
PostProcessor = TextNormalizer
PostProcesser = TextNormalizer
TranscriptionNormalizer = TextNormalizer
S1Normalizer = TextNormalizer
