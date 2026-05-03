import logging
import os
from typing import Optional

import openai

logger = logging.getLogger(__name__)

class Summarizer:
    def __init__(self, api_base: str, api_key: str, model: str, prompt: str):
        self.client = openai.OpenAI(base_url=api_base, api_key=api_key or "no-key")
        self.model = model
        self.prompt = prompt
    
    def summarize(self, transcription: str, language: str = "de") -> str:
        system_msg = self.prompt or "Fasse den folgenden Text prägnant zusammen."
        user_msg = f"Sprache: {language}\n\n{transcription}"
        
        logger.info(f"Summarizing via {self.model} ({language})")
        
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.3,
                max_tokens=512,
            )
            summary = resp.choices[0].message.content.strip()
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
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.3,
                max_tokens=256,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Voice description failed: {e}")
            return None
