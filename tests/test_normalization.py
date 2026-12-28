import pytest

from src.normalization import TranscriptNormalizer
from src.retry import RetryableNormalizer

SYSTEM_PROMPT = "You are a text normalizer for speech-to-text transcripts."
CONTROL = "[Styling: semi-formal] [Structure: prose] [Context: general]"


def _build_normalizer(keep_alive=None) -> TranscriptNormalizer:
    return TranscriptNormalizer(
        api_base="http://localhost:11434/v1",
        model="hf.co/superwhisper/s1-mini-GGUF:Q4_K_M",
        system_prompt=SYSTEM_PROMPT,
        control=CONTROL,
        keep_alive=keep_alive,
    )


def _capture_reply(monkeypatch, reply):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": reply}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("src.normalization.requests.post", fake_post)
    return captured


def test_normalizer_sends_the_raw_generate_prompt_the_model_was_trained_on(monkeypatch):
    captured = _capture_reply(monkeypatch, "Ich komme morgen.")

    _build_normalizer().normalize("  ich komme äh morgen  ")

    payload = captured["json"]
    assert captured["url"] == "http://localhost:11434/api/generate"
    assert payload["raw"] is True
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0.0
    assert payload["prompt"] == (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{CONTROL}\nich komme äh morgen<|im_end|>\n"
        "<|im_start|>assistant\n\n</think>\n\n"
    )


def test_normalizer_keeps_the_model_alive_after_a_transcription(monkeypatch):
    captured = _capture_reply(monkeypatch, "Ich komme morgen.")

    _build_normalizer(keep_alive="5m").normalize("ich komme morgen")

    assert captured["json"]["keep_alive"] == "5m"


def test_empty_reply_raises_so_the_caller_can_fall_back(monkeypatch):
    _capture_reply(monkeypatch, "   ")

    with pytest.raises(RuntimeError, match="empty response"):
        _build_normalizer().normalize("ähm")


def test_retryable_normalizer_returns_the_raw_transcript_when_every_attempt_fails(monkeypatch):
    _capture_reply(monkeypatch, "")
    monkeypatch.setattr("src.retry.time.sleep", lambda seconds: None)

    normalizer = RetryableNormalizer(_build_normalizer(), max_attempts=2)

    assert normalizer.normalize("ähm also") == "ähm also"


def test_retryable_normalizer_returns_the_cleaned_transcript(monkeypatch):
    _capture_reply(monkeypatch, "Ich komme morgen.")

    normalizer = RetryableNormalizer(_build_normalizer(), max_attempts=2)

    assert normalizer.normalize("ich komme äh morgen") == "Ich komme morgen."
