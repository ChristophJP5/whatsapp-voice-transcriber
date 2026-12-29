import logging
from pathlib import Path
from types import SimpleNamespace

from src.audio.chunker import AudioChunker


def test_short_audio_is_not_split(monkeypatch, tmp_path):
    audio = tmp_path / "short.wav"
    audio.write_bytes(b"wav")
    calls = []
    chunker = AudioChunker(chunk_length_seconds=300.0, overlap_seconds=2.0)
    monkeypatch.setattr(chunker, "get_duration", lambda path: 100.0)
    monkeypatch.setattr(
        "src.audio.chunker.subprocess.run",
        lambda *args, **kwargs: calls.append(args),
    )

    chunks = chunker.split(str(audio), str(tmp_path / "chunks"))

    assert chunks == [str(audio)]
    assert calls == []


def test_long_audio_is_split_with_overlap(monkeypatch, tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"wav")
    out_dir = tmp_path / "chunks"
    commands = []
    chunker = AudioChunker(chunk_length_seconds=300.0, overlap_seconds=2.0)
    monkeypatch.setattr(chunker, "get_duration", lambda path: 650.0)

    def fake_run(cmd, capture_output, text, timeout):
        commands.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("src.audio.chunker.subprocess.run", fake_run)

    chunks = chunker.split(str(audio), str(out_dir))

    assert [Path(chunk).name for chunk in chunks] == [
        "voice_chunk_000.wav",
        "voice_chunk_001.wav",
        "voice_chunk_002.wav",
    ]
    assert all(Path(chunk).parent == out_dir for chunk in chunks)
    windows = [
        (float(cmd[cmd.index("-ss") + 1]), float(cmd[cmd.index("-t") + 1]))
        for cmd in commands
    ]
    assert windows == [(0.0, 300.0), (298.0, 302.0), (598.0, 52.0)]


def test_failed_chunk_is_skipped(monkeypatch, tmp_path, caplog):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"wav")
    chunker = AudioChunker(chunk_length_seconds=300.0, overlap_seconds=2.0)
    monkeypatch.setattr(chunker, "get_duration", lambda path: 650.0)
    call_count = {"value": 0}

    def fake_run(cmd, capture_output, text, timeout):
        call_count["value"] += 1
        return SimpleNamespace(
            returncode=1 if call_count["value"] == 2 else 0,
            stdout="",
            stderr="boom",
        )

    monkeypatch.setattr("src.audio.chunker.subprocess.run", fake_run)

    with caplog.at_level(logging.ERROR):
        chunks = chunker.split(str(audio), str(tmp_path / "chunks"))

    assert [Path(chunk).name for chunk in chunks] == [
        "voice_chunk_000.wav",
        "voice_chunk_002.wav",
    ]
    assert "Failed to create chunk 1" in caplog.text


def test_cleanup_removes_chunk_files(tmp_path):
    chunks = []
    for index in range(2):
        chunk = tmp_path / f"chunk_{index}.wav"
        chunk.write_bytes(b"wav")
        chunks.append(str(chunk))

    AudioChunker().cleanup(chunks + [str(tmp_path / "missing.wav")])

    assert not any(Path(chunk).exists() for chunk in chunks)


def test_get_duration_returns_zero_when_probe_fails(monkeypatch, tmp_path):
    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"wav")
    chunker = AudioChunker()

    monkeypatch.setattr(
        "src.audio.chunker.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr=""),
    )
    assert chunker.get_duration(str(audio)) == 0.0

    monkeypatch.setattr(
        "src.audio.chunker.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="not-a-number", stderr=""),
    )
    assert chunker.get_duration(str(audio)) == 0.0
