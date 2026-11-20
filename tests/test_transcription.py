import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from src.transcription import WhisperTranscriber


class DummyChunker:
    def __init__(self, *args, **kwargs):
        self.cleaned = None

    def get_duration(self, path):
        return 5

    def split(self, path, chunks_dir):
        return [path]

    def cleanup(self, chunks):
        self.cleaned = chunks


def test_uses_faster_whisper_for_builtin_model(monkeypatch):
    class FakeWhisperModel:
        def __init__(self, model_name, device, compute_type):
            self.model_name = model_name
            self.device = device
            self.compute_type = compute_type

    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", faster_whisper)

    transcriber = WhisperTranscriber(model_name="small")

    assert transcriber._backend == "faster-whisper"
    assert transcriber._model.model_name == "small"


def test_uses_qwen_asr_backend_for_qwen_model(monkeypatch, tmp_path):
    class UnexpectedWhisperModel:
        def __init__(self, *args, **kwargs):
            raise AssertionError("faster-whisper should not be used for Qwen ASR models")

    class FakeQwen3ASRModel:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            assert model_name == "Qwen/Qwen3-ASR-0.6B"
            assert kwargs == {"dtype": "float32", "device_map": "cpu"}

            class FakeLoadedModel:
                def transcribe(self, audio, language=None):
                    assert audio.endswith("sample.wav")
                    assert language is None
                    return [SimpleNamespace(text="Hallo Qwen", language="German")]

            return FakeLoadedModel()

    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.WhisperModel = UnexpectedWhisperModel

    qwen_asr = ModuleType("qwen_asr")
    qwen_asr.Qwen3ASRModel = FakeQwen3ASRModel

    torch = ModuleType("torch")
    torch.float16 = "float16"
    torch.float32 = "float32"
    torch.bfloat16 = "bfloat16"
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))

    monkeypatch.setitem(sys.modules, "faster_whisper", faster_whisper)
    monkeypatch.setitem(sys.modules, "qwen_asr", qwen_asr)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    transcriber = WhisperTranscriber(model_name="Qwen/Qwen3-ASR-0.6B")
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"wav")

    transcription, language = transcriber.transcribe(str(audio_file))

    assert transcriber._backend == "qwen-asr"
    assert transcription == "Hallo Qwen"
    assert language == "de"


def test_qwen_auto_device_prefers_mps_when_available():
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.device = "auto"

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))

    assert WhisperTranscriber._resolve_qwen_device(transcriber, torch) == "mps"


def test_qwen_explicit_mps_device_is_preserved():
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.device = "mps"

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))

    assert WhisperTranscriber._resolve_qwen_device(transcriber, torch) == "mps"


def test_qwen_retries_on_cpu_after_metal_oom(monkeypatch, tmp_path):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"wav")

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "Qwen/Qwen3-ASR-0.6B"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "qwen-asr"
    transcriber._active_device = "mps"
    transcriber._qwen_cpu_fallback_used = False
    transcriber._default_language = lambda: "de"
    transcriber._split_audio = lambda audio_path, output_dir: [str(audio_file)]

    attempts = []

    def fake_transcribe_chunk(chunk_path):
        attempts.append(transcriber._active_device)
        if transcriber._active_device == "mps":
            raise RuntimeError(
                "Error: command buffer exited with error status. Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
            )
        return ("Hallo nach CPU-Fallback", "de")

    fallback_calls = []

    def fake_fallback():
        fallback_calls.append(True)
        transcriber._active_device = "cpu"
        transcriber._qwen_cpu_fallback_used = True

    transcriber._transcribe_chunk = fake_transcribe_chunk
    transcriber._fallback_qwen_to_cpu = fake_fallback

    transcription, language = WhisperTranscriber.transcribe(transcriber, str(audio_file))

    assert attempts == ["mps", "cpu"]
    assert fallback_calls == [True]
    assert transcription == "Hallo nach CPU-Fallback"
    assert language == "de"


def test_releases_mps_cache_after_transcription(monkeypatch, tmp_path):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    torch_mps = SimpleNamespace(
        synchronize=lambda: calls.append("sync"),
        empty_cache=lambda: calls.append("empty"),
    )
    torch = ModuleType("torch")
    torch.mps = torch_mps
    monkeypatch.setitem(sys.modules, "torch", torch)

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"wav")

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "Qwen/Qwen3-ASR-0.6B"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "qwen-asr"
    transcriber._active_device = "mps"
    transcriber._qwen_cpu_fallback_used = False
    transcriber._model = object()
    transcriber._default_language = lambda: "de"
    transcriber._split_audio = lambda audio_path, output_dir: [str(audio_file)]
    transcriber._transcribe_chunk = lambda chunk_path: ("Hallo", "de")

    calls = []

    transcription, language = WhisperTranscriber.transcribe(transcriber, str(audio_file))

    assert transcription == "Hallo"
    assert language == "de"
    assert calls == ["sync", "empty"]


def test_unload_drops_model_and_resets_qwen_state(monkeypatch):
    calls = []

    monkeypatch.setattr("src.transcription.gc.collect", lambda: calls.append("gc"))

    torch_mps = SimpleNamespace(
        synchronize=lambda: calls.append("sync"),
        empty_cache=lambda: calls.append("empty"),
    )
    torch = ModuleType("torch")
    torch.mps = torch_mps
    monkeypatch.setitem(sys.modules, "torch", torch)

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "Qwen/Qwen3-ASR-0.6B"
    transcriber._model = object()
    transcriber._active_device = "mps"
    transcriber._qwen_cpu_fallback_used = True

    WhisperTranscriber.unload(transcriber)

    assert transcriber._model is None
    assert transcriber._active_device is None
    assert transcriber._qwen_cpu_fallback_used is False
    assert calls == ["gc", "sync", "empty"]


def test_transcribe_reloads_model_after_unload(tmp_path):
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"wav")

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "Qwen/Qwen3-ASR-0.6B"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "qwen-asr"
    transcriber._model = None
    transcriber._active_device = None
    transcriber._qwen_cpu_fallback_used = False
    transcriber._default_language = lambda: "de"
    transcriber._split_audio = lambda audio_path, output_dir: [str(audio_file)]
    transcriber._release_backend_memory = lambda device=None: None

    load_calls = []

    def fake_load_model():
        load_calls.append("load")
        transcriber._model = object()

    transcriber._load_model = fake_load_model
    transcriber._transcribe_chunk = lambda chunk_path: ("Neu geladen", "de")

    transcription, language = WhisperTranscriber.transcribe(transcriber, str(audio_file))

    assert load_calls == ["load"]
    assert transcription == "Neu geladen"
    assert language == "de"


def test_falls_back_to_transformers_for_huggingface_model(monkeypatch, tmp_path):
    class FailingWhisperModel:
        def __init__(self, *args, **kwargs):
            raise ValueError("not a valid ctranslate2 model")

    class FakeSpeechModel:
        def __init__(self):
            self.moved_to = None
            self.generation_config = SimpleNamespace(
                task_to_id={"transcribe": 1},
                no_timestamps_token_id=50363,
                decoder_start_token_id=50258,
                begin_suppress_tokens=[220, 50256],
                suppress_tokens=[],
            )

        def to(self, device):
            self.moved_to = device

    fake_model = FakeSpeechModel()

    class FakeAutoModelForSpeechSeq2Seq:
        @staticmethod
        def from_pretrained(model_name, torch_dtype):
            assert model_name == "primeline/whisper-large-v3-german"
            assert torch_dtype == "float32"
            return fake_model

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_name):
            assert model_name == "primeline/whisper-large-v3-german"
            return SimpleNamespace(tokenizer="tok", feature_extractor="fe")

    captured = {}

    def fake_pipeline(task, model, tokenizer, feature_extractor, torch_dtype, device):
        captured.update(
            {
                "task": task,
                "model": model,
                "tokenizer": tokenizer,
                "feature_extractor": feature_extractor,
                "dtype": torch_dtype,
                "device": device,
            }
        )
        return lambda *args, **kwargs: {"text": "Hallo Welt", "language": "de"}

    faster_whisper = ModuleType("faster_whisper")
    faster_whisper.WhisperModel = FailingWhisperModel

    transformers = ModuleType("transformers")
    transformers.AutoModelForSpeechSeq2Seq = FakeAutoModelForSpeechSeq2Seq
    transformers.AutoProcessor = FakeAutoProcessor
    transformers.pipeline = fake_pipeline

    torch = ModuleType("torch")
    torch.float16 = "float16"
    torch.float32 = "float32"
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))

    monkeypatch.setitem(sys.modules, "faster_whisper", faster_whisper)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    transcriber = WhisperTranscriber(model_name="primeline/whisper-large-v3-german")
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"wav")

    transcription, language = transcriber.transcribe(str(audio_file))

    assert transcriber._backend == "transformers"
    assert fake_model.moved_to == "cpu"
    assert captured["task"] == "automatic-speech-recognition"
    assert captured["dtype"] == "float32"
    assert transcription == "Hallo Welt"
    assert language == "de"


def test_refreshes_outdated_whisper_generation_config(monkeypatch):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    refreshed_generation_config = SimpleNamespace(
        task_to_id={"transcribe": 1},
        no_timestamps_token_id=50363,
        decoder_start_token_id=50258,
        begin_suppress_tokens=[220, 50256],
        suppress_tokens=[],
        forced_decoder_ids=None,
        task=None,
        language=None,
    )
    requested = {}

    class FakeGenerationConfig:
        @staticmethod
        def from_pretrained(model_name):
            requested["model_name"] = model_name
            return refreshed_generation_config

    transformers = ModuleType("transformers")
    transformers.GenerationConfig = FakeGenerationConfig
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    model = SimpleNamespace(generation_config=SimpleNamespace(task_to_id={"transcribe": 1}))
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "primeline/whisper-large-v3-german"
    transcriber._transformers_generate_kwargs = {}

    WhisperTranscriber._configure_transformers_generation(transcriber, model)

    assert requested["model_name"] == "openai/whisper-large-v3"
    assert model.generation_config is refreshed_generation_config
    assert transcriber._transformers_generate_kwargs == {"task": "transcribe"}


def test_transformers_backend_uses_language_hint_when_pipeline_has_none(monkeypatch):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "primeline/whisper-large-v3-german"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "transformers"
    transcriber._transformers_generate_kwargs = {"task": "transcribe"}
    transcriber._model = lambda *args, **kwargs: {"text": "Hallo zusammen"}

    text, language = transcriber._transcribe_chunk(str(Path("demo.wav")))

    assert text == "Hallo zusammen"
    assert language == "de"


def test_transformers_backend_replays_first_chunk_with_detected_language(monkeypatch):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    calls = []

    def fake_pipeline(path, **kwargs):
        calls.append(kwargs)
        generate_kwargs = kwargs.get("generate_kwargs", {})
        if kwargs.get("return_language"):
            return {"text": "Hello there", "language": "de"}
        if generate_kwargs.get("language") == "de":
            return {"text": "Hallo zusammen", "language": "de"}
        return {"text": "Hello there", "language": "en"}

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "steja/whisper-small-german"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "transformers"
    transcriber._transformers_generate_kwargs = {"task": "transcribe"}
    transcriber._model = fake_pipeline

    text, language = transcriber._transcribe_chunk(str(Path("demo.wav")))

    assert calls[0]["return_language"] is True
    assert calls[1]["generate_kwargs"] == {"task": "transcribe", "language": "de"}
    assert text == "Hallo zusammen"
    assert language == "de"


def test_transformers_backend_reuses_detected_language_for_following_chunks(monkeypatch, tmp_path):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    calls = []

    def fake_pipeline(path, **kwargs):
        calls.append((path, kwargs))
        generate_kwargs = kwargs.get("generate_kwargs", {})

        if path.endswith("sample.wav") and kwargs.get("return_language"):
            return {"text": "Hello there", "language": "de"}

        if generate_kwargs.get("language") == "de":
            if path.endswith("sample.wav"):
                return {"text": "Guten Tag", "language": "de"}
            return {"text": "Wie geht's", "language": "de"}

        return {"text": "Hello there", "language": "en"}

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"wav")

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "steja/whisper-small-german"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "transformers"
    transcriber._transformers_generate_kwargs = {"task": "transcribe"}
    transcriber._model = fake_pipeline
    transcriber._default_language = lambda: "de"
    transcriber._split_audio = lambda audio_path, output_dir: [str(audio_file), "chunk-2.wav"]

    text, language = WhisperTranscriber.transcribe(transcriber, str(audio_file))

    assert text == "Guten Tag Wie geht's"
    assert language == "de"
    assert calls[1][1]["generate_kwargs"] == {"task": "transcribe", "language": "de"}
    assert calls[2][1]["generate_kwargs"] == {"task": "transcribe", "language": "de"}


def test_transcribe_merges_overlapping_chunk_text(monkeypatch, tmp_path):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"wav")

    chunk_outputs = iter(
        [
            ("Das ist ein Test mit", "de"),
            ("Test mit mehrfachen Woertern", "de"),
            ("mehrfachen Woertern am Ende", "de"),
        ]
    )

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "large-v3-german"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "faster-whisper"
    transcriber._model = object()
    transcriber._split_audio = lambda audio_path, output_dir: ["chunk-1.wav", "chunk-2.wav", "chunk-3.wav"]
    transcriber._transcribe_chunk = lambda chunk_path: next(chunk_outputs)

    text, language = WhisperTranscriber.transcribe(transcriber, str(audio_file))

    assert text == "Das ist ein Test mit mehrfachen Woertern am Ende"
    assert language == "de"


def test_transformers_backend_skips_explicit_task_for_outdated_generation_config(monkeypatch):
    monkeypatch.setattr("src.transcription.AudioChunker", DummyChunker)

    calls = {}

    def fake_pipeline(path, **kwargs):
        calls["path"] = path
        calls["kwargs"] = kwargs
        return {"text": "Hallo zusammen", "language": "de"}

    generation_config = SimpleNamespace(
        forced_decoder_ids=[(1, 2)],
        task="translate",
        language="de",
    )
    model = SimpleNamespace(generation_config=generation_config)

    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber.model_name = "primeline/whisper-large-v3-german"
    transcriber.device = "auto"
    transcriber.chunker = DummyChunker()
    transcriber._backend = "transformers"
    transcriber._model = fake_pipeline

    WhisperTranscriber._configure_transformers_generation(transcriber, model)
    text, language = transcriber._transcribe_chunk(str(Path("demo.wav")))

    assert transcriber._transformers_generate_kwargs == {}
    assert generation_config.forced_decoder_ids is None
    assert generation_config.task is None
    assert generation_config.language is None
    assert calls["kwargs"] == {}
    assert text == "Hallo zusammen"
    assert language == "de"


def test_transformers_backend_caps_chunk_length_to_30_seconds(monkeypatch):
    transcriber = WhisperTranscriber.__new__(WhisperTranscriber)
    transcriber._backend = "transformers"
    transcriber.chunker = SimpleNamespace(chunk_length=300.0, overlap=2.0)

    captured = {}

    class FakeChunker:
        def __init__(self, chunk_length_seconds, overlap_seconds):
            captured["chunk_length_seconds"] = chunk_length_seconds
            captured["overlap_seconds"] = overlap_seconds

        def split(self, audio_path, output_dir):
            captured["audio_path"] = audio_path
            captured["output_dir"] = output_dir
            return ["chunk-a.wav", "chunk-b.wav"]

    monkeypatch.setattr("src.transcription.AudioChunker", FakeChunker)

    chunks = WhisperTranscriber._split_audio(transcriber, "demo.wav", "chunks")

    assert captured["chunk_length_seconds"] == 27.0
    assert captured["overlap_seconds"] == 2.0
    assert chunks == ["chunk-a.wav", "chunk-b.wav"]