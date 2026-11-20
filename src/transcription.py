import logging
import os
import platform
import re
import time
import gc
import subprocess
from pathlib import Path
from typing import Optional, Tuple

from src.audio.chunker import AudioChunker

logger = logging.getLogger(__name__)

REQUIRED_WHISPER_GENERATION_CONFIG_ATTRS = (
    "no_timestamps_token_id",
    "decoder_start_token_id",
    "begin_suppress_tokens",
    "suppress_tokens",
)

KNOWN_FASTER_WHISPER_MODELS = {
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large",
    "large-v1",
    "large-v2",
    "large-v3",
    "distil-large-v2",
    "distil-large-v3",
    "turbo",
}

TRANSFORMERS_MAX_CHUNK_SECONDS = 29.0
WORD_BOUNDARY_RE = re.compile(r"\S+")
LANGUAGE_NAME_ALIASES = {
    "arabic": "ar",
    "cantonese": "yue",
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "malay": "ms",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "vietnamese": "vi",
}


class WhisperTranscriber:
    def __init__(self, model_name: str = "large-v3", device: str = "auto", chunk_length_minutes: float = 5.0):
        self.model_name = model_name
        self.device = device
        self.chunker = AudioChunker(chunk_length_seconds=chunk_length_minutes * 60)
        self._model = None
        self._backend = None
        self._active_device = None
        self._qwen_cpu_fallback_used = False
        self._transformers_generate_kwargs = {}
        self._load_model()

    def _load_model(self):
        if self._is_canary_model():
            try:
                self._model = self._resolve_canary_model_path()
                self._backend = "canary"
                logger.info(f"Loaded ASR model via transcribe.cpp: {self._model}")
                return
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to resolve Canary model '{self.model_name}': {exc}"
                ) from exc

        if self._is_qwen_asr_model():
            try:
                self._load_qwen_asr_model()
                return
            except ImportError as exc:
                raise RuntimeError("Qwen ASR backend not installed. Run: pip install -U qwen-asr") from exc
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load Qwen ASR model '{self.model_name}' with qwen-asr: {exc}"
                ) from exc

        faster_whisper_error = None

        try:
            self._load_faster_whisper_model()
            return
        except ImportError as exc:
            faster_whisper_error = exc
        except Exception as exc:
            faster_whisper_error = exc
            if not self._should_try_transformers_fallback():
                raise RuntimeError(
                    f"Failed to load Whisper model '{self.model_name}' with faster-whisper: {exc}"
                ) from exc

        if self._should_try_transformers_fallback():
            try:
                self._load_transformers_model()
                return
            except ImportError as exc:
                raise RuntimeError(
                    "Transformers backend not installed. Run: pip install transformers torch"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load Whisper model '{self.model_name}' with faster-whisper and transformers backends: {faster_whisper_error}; {exc}"
                ) from exc

        if isinstance(faster_whisper_error, ImportError):
            raise RuntimeError("faster-whisper not installed. Run: pip install faster-whisper") from faster_whisper_error

        raise RuntimeError(
            f"Failed to load Whisper model '{self.model_name}' with faster-whisper: {faster_whisper_error}"
        ) from faster_whisper_error

    def unload(self) -> None:
        if self._model is None:
            self._qwen_cpu_fallback_used = False
            return

        active_device = self._active_device
        self._model = None
        self._release_backend_memory(device=active_device)
        self._active_device = None
        self._qwen_cpu_fallback_used = False
        logger.info("Unloaded transcription model: %s", self.model_name)

    def _load_faster_whisper_model(self):
        from faster_whisper import WhisperModel

        compute = "auto"
        if self.device == "cpu":
            compute = "int8"

        self._model = WhisperModel(self.model_name, device=self.device, compute_type=compute)
        self._backend = "faster-whisper"
        logger.info(f"Loaded Whisper model via faster-whisper: {self.model_name}")

    def _load_qwen_asr_model(self, preferred_device: Optional[str] = None):
        import torch
        from qwen_asr import Qwen3ASRModel

        load_kwargs = self._build_qwen_asr_load_kwargs(torch, preferred_device=preferred_device)
        self._model = Qwen3ASRModel.from_pretrained(self.model_name, **load_kwargs)
        self._backend = "qwen-asr"
        self._active_device = load_kwargs["device_map"]
        logger.info(f"Loaded ASR model via qwen-asr: {self.model_name} ({self._active_device})")

    def _load_transformers_model(self):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        resolved_device = self._resolve_torch_device(torch)
        dtype = torch.float16 if resolved_device == "cuda" else torch.float32

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        )
        model.to(resolved_device)
        self._configure_transformers_generation(model)

        processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=dtype,
            device=resolved_device,
        )
        self._backend = "transformers"
        logger.info(f"Loaded Whisper model via transformers: {self.model_name}")

    def _configure_transformers_generation(self, model) -> None:
        generation_config = getattr(model, "generation_config", None)
        self._transformers_generate_kwargs = {"task": "transcribe"}

        if self._needs_whisper_generation_config_refresh(generation_config):
            refreshed_generation_config = self._load_reference_whisper_generation_config()
            if refreshed_generation_config is not None:
                model.generation_config = refreshed_generation_config
                generation_config = refreshed_generation_config

        if generation_config is None:
            return

        forced_decoder_ids = getattr(generation_config, "forced_decoder_ids", None)
        if forced_decoder_ids:
            generation_config.forced_decoder_ids = None
            logger.info("Cleared outdated Whisper forced_decoder_ids from generation config")

        for attr_name in ("task", "language"):
            if hasattr(generation_config, attr_name):
                setattr(generation_config, attr_name, None)

        task_to_id = getattr(generation_config, "task_to_id", None)
        if isinstance(task_to_id, dict) and "transcribe" in task_to_id:
            return

        self._transformers_generate_kwargs = {}
        logger.warning(
            "Whisper generation config for '%s' is outdated; using checkpoint defaults instead of explicit task selection",
            self.model_name,
        )

    def _needs_whisper_generation_config_refresh(self, generation_config) -> bool:
        if generation_config is None:
            return True

        return any(
            not hasattr(generation_config, attr_name) or getattr(generation_config, attr_name) is None
            for attr_name in REQUIRED_WHISPER_GENERATION_CONFIG_ATTRS
        )

    def _load_reference_whisper_generation_config(self):
        reference_model = self._reference_whisper_generation_config_model()
        if reference_model is None:
            return None

        try:
            from transformers import GenerationConfig

            generation_config = GenerationConfig.from_pretrained(reference_model)
            logger.info(
                "Loaded Whisper generation config from '%s' for '%s'",
                reference_model,
                self.model_name,
            )
            return generation_config
        except Exception as exc:
            logger.warning(
                "Failed to load Whisper generation config from '%s' for '%s': %s",
                reference_model,
                self.model_name,
                exc,
            )
            return None

    def _reference_whisper_generation_config_model(self) -> Optional[str]:
        normalized_name = self.model_name.lower()

        reference_models = (
            ("large-v3", "openai/whisper-large-v3"),
            ("large-v2", "openai/whisper-large-v2"),
            ("large-v1", "openai/whisper-large"),
            ("medium.en", "openai/whisper-medium.en"),
            ("medium", "openai/whisper-medium"),
            ("small.en", "openai/whisper-small.en"),
            ("small", "openai/whisper-small"),
            ("base.en", "openai/whisper-base.en"),
            ("base", "openai/whisper-base"),
            ("tiny.en", "openai/whisper-tiny.en"),
            ("tiny", "openai/whisper-tiny"),
            ("large", "openai/whisper-large"),
        )

        for fragment, reference_model in reference_models:
            if fragment in normalized_name:
                return reference_model

        return None

    def _should_try_transformers_fallback(self) -> bool:
        model_path = Path(self.model_name)
        return self.model_name not in KNOWN_FASTER_WHISPER_MODELS and (
            "/" in self.model_name or model_path.exists()
        )

    def _is_qwen_asr_model(self) -> bool:
        normalized_name = self.model_name.lower()
        return "qwen3-asr" in normalized_name or "qwen3_asr" in normalized_name

    def _is_canary_model(self) -> bool:
        normalized_name = self.model_name.lower()
        return "canary" in normalized_name or normalized_name.endswith(".gguf") and "canary" in normalized_name

    def _resolve_canary_model_path(self) -> str:
        from pathlib import Path

        candidate = Path(self.model_name)
        if candidate.exists():
            return str(candidate)

        # Support Hugging Face repo ids like "handy-computer/canary-180m-flash-gguf"
        if "/" in self.model_name and not self.model_name.startswith("http"):
            try:
                from huggingface_hub import hf_hub_download

                return hf_hub_download(
                    repo_id=self.model_name,
                    filename="canary-180m-flash-Q4_K_M.gguf",
                )
            except Exception as exc:
                raise RuntimeError(f"Could not download Canary model from '{self.model_name}': {exc}") from exc

        if self.model_name.startswith("http"):
            try:
                from huggingface_hub import hf_hub_download

                # Best-effort: treat the last path segment as a file name in the repo root
                repo_id = self.model_name.split("huggingface.co/")[-1].split("/blob/")[0]
                filename = self.model_name.split("/")[-1]
                return hf_hub_download(repo_id=repo_id, filename=filename)
            except Exception as exc:
                raise RuntimeError(f"Could not download Canary model from URL '{self.model_name}': {exc}") from exc

        raise FileNotFoundError(f"Canary model not found: {self.model_name}")

    def _build_qwen_asr_load_kwargs(self, torch, preferred_device: Optional[str] = None) -> dict:
        resolved_device = preferred_device or self._resolve_qwen_device(torch)

        if resolved_device == "cuda":
            dtype = getattr(torch, "bfloat16", getattr(torch, "float16", None))
            return {
                "dtype": dtype,
                "device_map": "cuda:0",
            }

        dtype = getattr(torch, "float32", None)
        return {
            "dtype": dtype,
            "device_map": resolved_device,
        }

    def _resolve_qwen_device(self, torch) -> str:
        return self._resolve_torch_device(torch)

    def _is_qwen_metal_oom_error(self, exc: Exception) -> bool:
        error_text = str(exc)
        normalized_error = error_text.lower()

        return any(
            marker in normalized_error
            for marker in (
                "metal performance shaders",
                "insufficient memory",
                "kiogpucommandbuffercallbackerroroutofmemory",
                "command buffer exited with error status",
                "mps",
            )
        )

    def _should_fallback_qwen_to_cpu(self, exc: Exception) -> bool:
        return (
            self._backend == "qwen-asr"
            and self.device == "auto"
            and self._active_device == "mps"
            and not self._qwen_cpu_fallback_used
            and self._is_qwen_metal_oom_error(exc)
        )

    def _fallback_qwen_to_cpu(self) -> None:
        logger.warning(
            "Qwen ASR hit a Metal/MPS memory error; reloading on CPU and retrying the transcription once"
        )
        self._model = None
        self._release_backend_memory(device="mps")
        self._load_qwen_asr_model(preferred_device="cpu")
        self._qwen_cpu_fallback_used = True

    def _release_backend_memory(self, device: Optional[str] = None) -> None:
        gc.collect()

        active_device = device or self._active_device
        if active_device != "mps":
            return

        try:
            import torch

            mps_module = getattr(torch, "mps", None)
            if mps_module is None:
                return

            synchronize = getattr(mps_module, "synchronize", None)
            if callable(synchronize):
                synchronize()

            empty_cache = getattr(mps_module, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
        except Exception as exc:
            logger.debug("Failed to release MPS memory cleanly: %s", exc)

    def _resolve_torch_device(self, torch) -> str:
        if self.device != "auto":
            return self.device

        if torch.cuda.is_available():
            return "cuda"

        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend and mps_backend.is_available():
            return "mps"

        return "cpu"

    def _transcribe_chunk(self, chunk_path: str) -> Tuple[str, str]:
        if self._backend == "faster-whisper":
            segments, info = self._model.transcribe(
                chunk_path,
                beam_size=5,
                vad_filter=True,
                language=None,
            )
            chunk_text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
            return chunk_text, getattr(info, "language", None) or self._default_language()

        if self._backend == "transformers":
            result, detected_language = self._run_transformers_transcription(chunk_path)
            if isinstance(result, dict):
                chunk_text = (result.get("text") or "").strip()
                return chunk_text, detected_language or self._default_language()
            return str(result).strip(), detected_language or self._default_language()

        if self._backend == "qwen-asr":
            return self._run_qwen_asr_transcription(chunk_path)

        if self._backend == "canary":
            return self._run_canary_transcription(chunk_path)

        raise RuntimeError("Unknown transcription backend")

    def _build_transformers_kwargs(
        self,
        *,
        language: Optional[str] = None,
        return_language: bool = False,
    ) -> dict:
        kwargs = {}
        generate_kwargs = dict(self._transformers_generate_kwargs)

        normalized_language = self._normalize_transformers_language(language)
        if normalized_language:
            generate_kwargs["language"] = normalized_language

        if generate_kwargs:
            kwargs["generate_kwargs"] = generate_kwargs

        if return_language:
            kwargs["return_language"] = True

        return kwargs

    def _normalize_transformers_language(self, language: Optional[str]) -> Optional[str]:
        if not language:
            return None

        normalized_language = language.strip().lower()
        if normalized_language.startswith("<|") and normalized_language.endswith("|>"):
            normalized_language = normalized_language[2:-2]

        normalized_language = LANGUAGE_NAME_ALIASES.get(normalized_language, normalized_language)

        return normalized_language or None

    def _run_qwen_asr_transcription(self, chunk_path: str) -> Tuple[str, str]:
        result = self._model.transcribe(audio=chunk_path, language=None)
        if not result:
            return "", self._default_language()

        first_item = result[0]
        if isinstance(first_item, dict):
            chunk_text = (first_item.get("text") or "").strip()
            detected_language = self._normalize_transformers_language(first_item.get("language"))
            return chunk_text, detected_language or self._default_language()

        chunk_text = (getattr(first_item, "text", "") or "").strip()
        detected_language = self._normalize_transformers_language(getattr(first_item, "language", None))
        return chunk_text, detected_language or self._default_language()

    def _run_transformers_transcription(self, chunk_path: str) -> Tuple[object, Optional[str]]:
        detection_result = self._model(
            chunk_path,
            **self._build_transformers_kwargs(return_language=True),
        )
        detected_language = self._normalize_transformers_language(
            self._extract_transformers_language(detection_result)
        )

        if not detected_language:
            fallback_language = self._normalize_transformers_language(self._default_language())
            if fallback_language != "unknown":
                detected_language = fallback_language

        if detected_language:
            forced_result = self._model(
                chunk_path,
                **self._build_transformers_kwargs(language=detected_language),
            )
            return forced_result, detected_language

        return detection_result, detected_language

    def _run_canary_transcription(self, chunk_path: str) -> Tuple[str, str]:
        model_path = self._model
        transcribe_binary = os.environ.get("TRANSCRIBE_CLI", "transcribe-cli")
        cmd = [transcribe_binary]
        # Prefer CPU on non-macOS platforms (e.g. Raspberry Pi Linux) where
        # Metal/CUDA backends are unavailable.
        if platform.system().lower() != "darwin":
            cmd += ["--backend", "cpu"]
        cmd += ["-m", str(model_path), str(chunk_path)]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except FileNotFoundError as exc:
            raise RuntimeError(
                "transcribe-cli not found. Install transcribe.cpp: https://github.com/handy-computer/transcribe.cpp"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(f"transcribe-cli failed: {result.stderr.strip() or result.stdout.strip()}")
        text = (result.stdout or "").strip()
        return text, self._default_language()

    def _split_audio(self, audio_path: str, output_dir: str):
        if self._backend == "canary":
            if self.chunker.chunk_length > 40.0:
                overlap_seconds = min(self.chunker.overlap, 2.0)
                chunk_length_seconds = 38.0
                logger.info(
                    "Canary backend limits effective chunk size to 40s; overriding configured %.1fs",
                    self.chunker.chunk_length,
                )
                canary_chunker = AudioChunker(
                    chunk_length_seconds=chunk_length_seconds,
                    overlap_seconds=overlap_seconds,
                )
                return canary_chunker.split(audio_path, output_dir)
            return self.chunker.split(audio_path, output_dir)

        if self._backend != "transformers" or self.chunker.chunk_length <= TRANSFORMERS_MAX_CHUNK_SECONDS:
            return self.chunker.split(audio_path, output_dir)

        overlap_seconds = min(self.chunker.overlap, max(0.0, TRANSFORMERS_MAX_CHUNK_SECONDS - 1.0))
        chunk_length_seconds = max(1.0, TRANSFORMERS_MAX_CHUNK_SECONDS - overlap_seconds)

        logger.info(
            "Transformers Whisper backend limits effective chunk size to %.1fs; overriding configured %.1fs with %.1fs chunks and %.1fs overlap",
            TRANSFORMERS_MAX_CHUNK_SECONDS,
            self.chunker.chunk_length,
            chunk_length_seconds,
            overlap_seconds,
        )
        transformers_chunker = AudioChunker(
            chunk_length_seconds=chunk_length_seconds,
            overlap_seconds=overlap_seconds,
        )
        return transformers_chunker.split(audio_path, output_dir)

    def _extract_transformers_language(self, result: dict) -> Optional[str]:
        language = result.get("language")
        if language:
            return language

        chunks = result.get("chunks")
        if not isinstance(chunks, list):
            return None

        for chunk in chunks:
            if isinstance(chunk, dict) and chunk.get("language"):
                return chunk["language"]

        return None

    def _default_language(self) -> str:
        model_name = self.model_name.lower()
        if "german" in model_name:
            return "de"
        if "english" in model_name:
            return "en"
        return "unknown"

    def _merge_chunk_text(self, accumulated_text: str, chunk_text: str) -> str:
        accumulated_text = accumulated_text.strip()
        chunk_text = chunk_text.strip()

        if not accumulated_text:
            return chunk_text
        if not chunk_text:
            return accumulated_text

        accumulated_words = WORD_BOUNDARY_RE.findall(accumulated_text)
        chunk_words = WORD_BOUNDARY_RE.findall(chunk_text)
        max_overlap = min(len(accumulated_words), len(chunk_words), 40)

        overlap_words = 0
        for overlap_size in range(max_overlap, 0, -1):
            accumulated_suffix = accumulated_words[-overlap_size:]
            chunk_prefix = chunk_words[:overlap_size]
            if [word.lower() for word in accumulated_suffix] == [word.lower() for word in chunk_prefix]:
                overlap_words = overlap_size
                break

        if overlap_words == 0:
            return f"{accumulated_text} {chunk_text}"

        word_matches = list(WORD_BOUNDARY_RE.finditer(chunk_text))
        if overlap_words >= len(word_matches):
            return accumulated_text

        remainder = chunk_text[word_matches[overlap_words].start():].lstrip()
        if not remainder:
            return accumulated_text

        return f"{accumulated_text} {remainder}"

    def transcribe(self, audio_path: str, max_audio_length_minutes: Optional[float] = None) -> Tuple[str, str]:
        try:
            if getattr(self, "_model", None) is None:
                logger.info("Reloading transcription model on demand: %s", self.model_name)
                self._load_model()

            audio_path = Path(audio_path)
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

            duration = self.chunker.get_duration(str(audio_path))
            if max_audio_length_minutes and duration > max_audio_length_minutes * 60:
                raise ValueError(f"Audio too long: {duration/60:.1f}min > {max_audio_length_minutes}min limit")

            chunks_dir = audio_path.parent / "chunks"
            chunks = self._split_audio(str(audio_path), str(chunks_dir))

            logger.info(f"Transcribing {len(chunks)} chunk(s) from {audio_path}")
            start = time.time()

            transcription = ""
            detected_language = None

            try:
                for i, chunk_path in enumerate(chunks):
                    logger.debug(f"Transcribing chunk {i+1}/{len(chunks)}: {chunk_path}")

                    if self._backend == "transformers" and detected_language:
                        result = self._model(
                            chunk_path,
                            **self._build_transformers_kwargs(language=detected_language),
                        )
                        if isinstance(result, dict):
                            chunk_text = (result.get("text") or "").strip()
                            chunk_language = detected_language
                        else:
                            chunk_text = str(result).strip()
                            chunk_language = detected_language
                    else:
                        chunk_text, chunk_language = self._transcribe_chunk(chunk_path)
                    transcription = self._merge_chunk_text(transcription, chunk_text)

                    if detected_language is None:
                        detected_language = self._normalize_transformers_language(chunk_language) or self._default_language()

                    logger.debug(f"Chunk {i+1} done: {len(chunk_text)} chars")
            finally:
                if len(chunks) > 1:
                    self.chunker.cleanup(chunks)

            detected_language = detected_language or self._default_language()

            elapsed = time.time() - start
            logger.info(f"Transcription done in {elapsed:.1f}s (lang: {detected_language}, {len(transcription)} chars)")

            return transcription, detected_language
        except Exception as exc:
            if self._should_fallback_qwen_to_cpu(exc):
                self._fallback_qwen_to_cpu()
                return self.transcribe(audio_path, max_audio_length_minutes)
            raise
        finally:
            self._release_backend_memory()
