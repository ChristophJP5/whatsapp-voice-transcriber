import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# S1-mini was trained with thinking off and no reasoning traces. The template
# must therefore end with an empty think block. Without this exact prefix the
# model answers with a stop token at once and returns nothing at all.
ASSISTANT_PREFIX = "<|im_start|>assistant\n\n</think>\n\n"


class TranscriptNormalizer:
    """Cleans a raw ASR transcript with the S1-mini normalizer.

    S1-mini is not a chat model: it wants one system prompt, one control line
    and the transcript, and it answers with plain text. The prompt is therefore
    sent as a raw completion, because every chat template Ollama offers puts a
    different prefix in front of the assistant turn.
    """

    def __init__(
        self,
        api_base: str,
        model: str,
        system_prompt: str,
        control: str,
        keep_alive: Optional[str] = None,
        num_predict: int = 1024,
    ):
        assert model, "model must not be empty"
        assert system_prompt.strip(), "system_prompt must not be empty"
        assert control.strip(), "control must not be empty"
        assert num_predict > 0, "num_predict must be positive"
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.system_prompt = system_prompt.strip()
        self.control = control.strip()
        self.keep_alive = keep_alive
        self.num_predict = num_predict

    def _generate_url(self) -> str:
        if self.api_base.endswith("/v1"):
            return f"{self.api_base[:-3]}/api/generate"
        if self.api_base.endswith("/api"):
            return f"{self.api_base}/generate"
        if self.api_base.endswith("/api/generate"):
            return self.api_base
        return f"{self.api_base}/api/generate"

    def _build_prompt(self, transcript: str) -> str:
        return (
            f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{self.control}\n{transcript.strip()}<|im_end|>\n"
            f"{ASSISTANT_PREFIX}"
        )

    def normalize(self, transcript: str) -> str:
        """Returns the cleaned transcript. Raises when the model answers nothing."""
        assert transcript is not None, "transcript must not be None"
        payload = {
            "model": self.model,
            "prompt": self._build_prompt(transcript),
            "raw": True,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": self.num_predict},
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        logger.info(f"Normalizing transcript via {self.model}")
        response = requests.post(self._generate_url(), json=payload, timeout=600)
        response.raise_for_status()
        text = (response.json().get("response") or "").strip()
        # S1 answers with an empty string for input that is nothing but filler.
        # The caller cannot tell that apart from a broken prompt, so treat both
        # as a failure and let the retry wrapper fall back to the raw transcript.
        if not text:
            raise RuntimeError("Normalizer returned an empty response")
        return text
