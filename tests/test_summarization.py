import pytest
from types import SimpleNamespace

from src.summarization import Summarizer


def test_ollama_provider_uses_native_chat_api_and_keep_alive(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "Kurzfassung"}}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("src.summarization.requests.post", fake_post)

    summarizer = Summarizer(
        api_base="http://localhost:11434/v1",
        api_key="",
        model="gemma4:e4b",
        prompt="Fasse zusammen",
        provider="ollama",
        keep_alive="0s",
    )

    summary = summarizer.summarize("Hallo Welt", "de")

    assert summary == "Kurzfassung"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["json"]["model"] == "gemma4:e4b"
    assert captured["json"]["keep_alive"] == "0s"
    assert captured["json"]["stream"] is False
    assert captured["json"]["think"] is False


def test_openai_compatible_provider_keeps_existing_client_flow(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, base_url, api_key):
            captured["base_url"] = base_url
            captured["api_key"] = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Ausgabe"))]
            )

    monkeypatch.setattr("src.summarization.openai.OpenAI", FakeOpenAI)

    summarizer = Summarizer(
        api_base="http://localhost:11434/v1",
        api_key="",
        model="gemma4:e4b",
        prompt="Fasse zusammen",
        provider="openai-compatible",
    )

    summary = summarizer.summarize("Hallo Welt", "de")

    assert summary == "Ausgabe"
    assert captured["base_url"] == "http://localhost:11434/v1"
    assert captured["kwargs"]["model"] == "gemma4:e4b"

def _capture_ollama_reply(monkeypatch, reply):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": reply}}

    def fake_post(url, json, timeout):
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("src.summarization.requests.post", fake_post)
    return captured


def test_summarize_sends_language_and_wrapped_text(monkeypatch):
    captured = _capture_ollama_reply(monkeypatch, "Kurzfassung")
    summarizer = Summarizer(
        api_base="http://localhost:11434/v1",
        api_key="",
        model="gemma3:1b",
        prompt="Fasse zusammen",
        provider="ollama",
    )

    summarizer.summarize("  Das ist ein Test.  ", "de")

    user_message = captured["json"]["messages"][1]["content"]
    assert user_message == "Sprache: de\n<text>Das ist ein Test.</text>"


def test_empty_completion_raises_instead_of_returning_empty_text(monkeypatch):
    _capture_ollama_reply(monkeypatch, "")
    summarizer = Summarizer(
        api_base="http://localhost:11434/v1",
        api_key="",
        model="gemma3:1b",
        prompt="Fasse zusammen",
        provider="ollama",
    )

    with pytest.raises(RuntimeError, match="empty response"):
        summarizer.summarize("Das ist ein Test.", "de")


def test_json_reply_is_unwrapped_to_plain_summary(monkeypatch):
    _capture_ollama_reply(monkeypatch, '```json\n{"zusammenfassung": "Ich komme später."}\n```')
    summarizer = Summarizer(
        api_base="http://localhost:11434/v1",
        api_key="",
        model="gemma3:1b",
        prompt="Fasse zusammen",
        provider="ollama",
    )

    assert summarizer.summarize("Das ist ein Test.", "de") == "Ich komme später."


def test_plain_prose_reply_is_returned_unchanged(monkeypatch):
    _capture_ollama_reply(monkeypatch, "Ich komme später.")
    summarizer = Summarizer(
        api_base="http://localhost:11434/v1",
        api_key="",
        model="gemma3:1b",
        prompt="Fasse zusammen",
        provider="ollama",
    )

    assert summarizer.summarize("Das ist ein Test.", "de") == "Ich komme später."
