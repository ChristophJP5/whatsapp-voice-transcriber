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