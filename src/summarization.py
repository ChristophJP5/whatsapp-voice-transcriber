import json
import logging
import re
from typing import Optional

import openai
import requests

logger = logging.getLogger(__name__)

JSON_REPLY_KEYS = ("zusammenfassung", "summary", "kernaussage", "text")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _format_user_text(text: str, language: str) -> str:
    """Wraps the transcript for prompts that expect a language line and text tags."""
    assert text is not None, "text must not be None"
    assert language, "language must not be empty"
    return f"Sprache: {language}\n<text>{text.strip()}</text>"


def _unwrap_reply(reply: str) -> str:
    """Returns the summary text from a JSON reply, or the reply unchanged.

    Small models follow the "answer with JSON" instruction to the letter, but
    some wrap it in a code fence and some add prose around it. When parsing
    fails, the raw reply is the best we have.
    """
    assert reply is not None, "reply must not be None"
    text = CODE_FENCE_RE.sub("", reply.strip()).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return text
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return text
    if not isinstance(data, dict):
        return text
    for key in JSON_REPLY_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().strip('"')
    return text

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
                # Thinking models put their answer into `thinking` and leave
                # `content` empty when it is enabled; we only read `content`.
                "think": False,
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
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise RuntimeError("LLM returned an empty response")
        return content
    
    def summarize(self, transcription: str, language: str = "de") -> str:
        system_msg = self.prompt or "Fasse den folgenden Text prägnant zusammen."
        user_msg = _format_user_text(transcription, language)
        
        logger.info(f"Summarizing via {self.model} ({language})")
        
        try:
            summary = self._create_chat_completion(
                [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
            )
            summary = _unwrap_reply(summary)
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

