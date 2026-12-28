import os
import yaml
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

@dataclass
class Config:
    phone_number: str
    send_to_self: bool
    models: dict
    api: dict
    features: dict
    routing: dict
    behavior: dict
    paths: dict
    _config_path: Optional[str] = None

    @classmethod
    def from_yaml(cls, path: str = "config.yaml") -> "Config":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        
        return cls(
            phone_number=raw.get("phone_number", ""),
            send_to_self=raw.get("send_to_self", True),
            models=raw.get("models", {}),
            api=raw.get("api", {}),
            features=raw.get("features", {}),
            routing=raw.get("routing", {}),
            behavior=raw.get("behavior", {}),
            paths=raw.get("paths", {}),
            _config_path=str(path),
        )

    @property
    def language(self) -> Optional[str]:
        return self.models.get("language")

    @property
    def normalize_transcription(self) -> bool:
        """Runs the cleanup pass between transcription and summarization."""
        return self.features.get("normalize_transcription", True)

    @property
    def remove_background_noise(self) -> bool:
        """Runs DeepFilterNet on the converted audio before transcription."""
        return self.features.get("remove_background_noise", True)

    @property
    def deep_filter_binary(self) -> Optional[str]:
        """Explicit path to deep-filter; empty means look in bin/ and PATH."""
        return self.paths.get("deep_filter_binary") or None

    @property
    def transcription_enabled(self) -> bool:
        """Whether voice transcription is enabled."""
        return self.features.get("transcription", self.features.get("transcribe", True))

    @property
    def transcribe(self) -> bool:
        """Alias for transcription_enabled."""
        return self.transcription_enabled
    
    def get_prompt(self, name: str) -> str:
        prompts_dir = Path(__file__).parent / "prompts"
        prompt_file = prompts_dir / f"{name}.md"
        if not prompt_file.exists():
            raise FileNotFoundError(f"Prompt not found: {prompt_file}")
        with open(prompt_file, "r", encoding="utf-8") as f:
            return f.read()
    
    def ensure_paths(self):
        for key in ["temp_dir", "log_dir"]:
            p = Path(self.paths.get(key, f"./{key}"))
            p.mkdir(parents=True, exist_ok=True)
