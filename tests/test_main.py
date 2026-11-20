from pathlib import Path
from types import SimpleNamespace

from src.main import DaemonApp


class DummyAudioProcessor:
    def __init__(self, wav_path):
        self.wav_path = wav_path

    def convert_to_wav(self, audio_path):
        return str(self.wav_path)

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
    app.summarizer = DummySummarizer(calls)
    app.router = SimpleNamespace(resolve_destination=lambda sender, source_chat=None: source_chat)
    app._pending_jobs = 0
    app._send_reply = lambda destination, message: calls.append("send")

    app._on_voice_message(str(audio_path), "49123@c.us", "49111@c.us")

    assert calls[:3] == ["transcribe", "unload", "summarize"]