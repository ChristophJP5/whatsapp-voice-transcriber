import logging
from pathlib import Path
from types import SimpleNamespace

from src.main import DaemonApp


class DummyAudioProcessor:
    def __init__(self, wav_path):
        self.wav_path = wav_path

    def convert_to_wav(self, audio_path):
        return str(self.wav_path)

    def remove_background_noise(self, wav_path):
        return str(wav_path)

    def get_duration(self, wav_path):
        return 5

    def cleanup(self, path):
        return None


class DummyTranscriber:
    def __init__(self, calls):
        self.calls = calls

    def transcribe(self, wav_path, max_audio_length_minutes=None):
        self.calls.append("transcribe")
        return ("Hallo Welt", "de")

    def unload(self):
        self.calls.append("unload")


class DummySummarizer:
    def __init__(self, calls):
        self.calls = calls

    def summarize(self, transcription, language):
        self.calls.append("summarize")
        return "Kurz"


class DummyNormalizer:
    def __init__(self, calls, replacement=None):
        self.calls = calls
        self.replacement = replacement

    def normalize(self, transcription):
        self.calls.append("normalize")
        return transcription if self.replacement is None else self.replacement


def test_daemon_unloads_transcriber_before_summarization(tmp_path):
    calls = []
    audio_path = tmp_path / "input.ogg"
    wav_path = tmp_path / "input.wav"
    audio_path.write_bytes(b"ogg")
    wav_path.write_bytes(b"wav")

    app = DaemonApp.__new__(DaemonApp)
    app.config = SimpleNamespace(
        behavior={"max_audio_length_minutes": 10},
        features={"describe_voice": False},
        phone_number="49123",
        get_prompt=lambda name: "",
    )
    app.audio_proc = DummyAudioProcessor(wav_path)
    app.transcriber = DummyTranscriber(calls)
    app.normalizer = DummyNormalizer(calls)
    app.summarizer = DummySummarizer(calls)
    app.router = SimpleNamespace(resolve_destination=lambda sender, source_chat=None: source_chat)
    app._pending_jobs = 0
    app._send_reply = lambda destination, message: calls.append(("send", message))

    app._on_voice_message(str(audio_path), "49123@c.us", "49111@c.us")

    assert [call[0] if isinstance(call, tuple) else call for call in calls[:4]] == [
        "transcribe",
        "unload",
        "normalize",
        "send",
    ]


def test_daemon_sends_the_normalized_transcript_not_the_raw_one(tmp_path):
    audio_path = tmp_path / "input.ogg"
    wav_path = tmp_path / "input.wav"
    audio_path.write_bytes(b"ogg")
    wav_path.write_bytes(b"wav")
    sent = []

    app = DaemonApp.__new__(DaemonApp)
    app.config = SimpleNamespace(
        behavior={"max_audio_length_minutes": 10},
        features={"describe_voice": False},
        phone_number="49123",
        get_prompt=lambda name: "",
    )
    app.audio_proc = DummyAudioProcessor(wav_path)
    app.transcriber = DummyTranscriber([])
    app.normalizer = DummyNormalizer([], replacement="Gereinigt: Hallo Welt")
    app.summarizer = DummySummarizer([])
    app.router = SimpleNamespace(resolve_destination=lambda sender, source_chat=None: source_chat)
    app._pending_jobs = 0
    app._send_reply = lambda destination, message: sent.append(message)

    app._on_voice_message(str(audio_path), "49123@c.us", "49111@c.us")

    assert sent == ["*Transkription:*\nGereinigt: Hallo Welt"]


def test_daemon_skips_normalization_when_disabled(tmp_path):
    calls = []
    audio_path = tmp_path / "input.ogg"
    wav_path = tmp_path / "input.wav"
    audio_path.write_bytes(b"ogg")
    wav_path.write_bytes(b"wav")

    app = DaemonApp.__new__(DaemonApp)
    app.config = SimpleNamespace(
        behavior={"max_audio_length_minutes": 10},
        features={"describe_voice": False},
        phone_number="49123",
        get_prompt=lambda name: "",
    )
    app.audio_proc = DummyAudioProcessor(wav_path)
    app.transcriber = DummyTranscriber(calls)
    app.normalizer = None
    app.summarizer = DummySummarizer(calls)
    app.router = SimpleNamespace(resolve_destination=lambda sender, source_chat=None: source_chat)
    app._pending_jobs = 0
    app._send_reply = lambda destination, message: calls.append("send")

    app._on_voice_message(str(audio_path), "49123@c.us", "49111@c.us")

    assert calls[:3] == ["transcribe", "unload", "send"]


def test_daemon_returns_failure_when_bridge_process_dies(monkeypatch, tmp_path):
    class FakeBridge:
        def __init__(self, **kwargs):
            pass

        def start(self):
            return None

        def wait_for_ready(self, timeout=None):
            return True

        def is_alive(self):
            return False

        def stop(self):
            return None

    monkeypatch.setattr("src.main.WhatsAppBridge", FakeBridge)

    app = DaemonApp.__new__(DaemonApp)
    app.config = SimpleNamespace(
        behavior={"max_audio_length_minutes": 10},
        features={"describe_voice": False},
        phone_number="49123",
        paths={"temp_dir": str(tmp_path)},
        get_prompt=lambda name: "",
    )
    app._pending_jobs = 0
    app._shutdown = False

    assert app.run() == 1


def test_normalization_is_enabled_by_default_and_can_be_turned_off(tmp_path):
    from src.config import Config

    config_path = tmp_path / "config.yaml"
    config_path.write_text("features:\n  describe_voice: false\n", encoding="utf-8")
    assert Config.from_yaml(str(config_path)).normalize_transcription is True

    config_path.write_text(
        "features:\n  describe_voice: false\n  normalize_transcription: false\n",
        encoding="utf-8",
    )
    assert Config.from_yaml(str(config_path)).normalize_transcription is False


def test_noise_removal_is_enabled_by_default_and_can_be_turned_off(tmp_path):
    from src.config import Config

    config_path = tmp_path / "config.yaml"
    config_path.write_text("features:\n  describe_voice: false\n", encoding="utf-8")
    assert Config.from_yaml(str(config_path)).remove_background_noise is True

    config_path.write_text(
        "features:\n  remove_background_noise: false\n",
        encoding="utf-8",
    )
    assert Config.from_yaml(str(config_path)).remove_background_noise is False


def test_deep_filter_binary_comes_from_paths(tmp_path):
    from src.config import Config

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "paths:\n  deep_filter_binary: /usr/local/bin/deep-filter\n",
        encoding="utf-8",
    )
    assert Config.from_yaml(str(config_path)).deep_filter_binary == "/usr/local/bin/deep-filter"


def test_empty_binary_path_falls_back_to_discovery(tmp_path):
    from src.config import Config

    config_path = tmp_path / "config.yaml"
    config_path.write_text('paths:\n  deep_filter_binary: ""\n', encoding="utf-8")
    assert Config.from_yaml(str(config_path)).deep_filter_binary is None


def test_daemon_logs_do_not_expose_phone_numbers(tmp_path, caplog):
    audio_path = tmp_path / "input.ogg"
    wav_path = tmp_path / "input.wav"
    audio_path.write_bytes(b"ogg")
    wav_path.write_bytes(b"wav")

    app = DaemonApp.__new__(DaemonApp)
    app.config = SimpleNamespace(
        behavior={"max_audio_length_minutes": 10},
        features={"describe_voice": False},
        phone_number="49123",
        get_prompt=lambda name: "",
    )
    app.audio_proc = DummyAudioProcessor(wav_path)
    app.transcriber = DummyTranscriber([])
    app.normalizer = DummyNormalizer([])
    app.summarizer = DummySummarizer([])
    app.router = SimpleNamespace(resolve_destination=lambda sender, source_chat=None: source_chat)
    app._pending_jobs = 0
    app._send_reply = lambda destination, message: None

    with caplog.at_level(logging.INFO):
        app._on_voice_message(str(audio_path), "49123@c.us", "49111@c.us")

    assert "49123" not in caplog.text
    assert "49111" not in caplog.text


def test_send_failure_log_does_not_expose_destination(caplog):
    class FailingBridge:
        def is_ready(self):
            return True

        def send_message(self, destination, message, reply_to=None):
            return False

    app = DaemonApp.__new__(DaemonApp)
    app.bridge = FailingBridge()

    with caplog.at_level(logging.ERROR):
        app._send_reply("49123@c.us", "Hallo")

    assert "Failed to send message" in caplog.text
    assert "49123" not in caplog.text
