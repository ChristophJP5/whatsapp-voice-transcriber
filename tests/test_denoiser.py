import sys
import wave
from pathlib import Path

from src.audio.denoiser import BackgroundNoiseRemover
from src.audio.processor import AudioProcessor


def write_wav(path: Path, seconds: float = 0.1, sample_rate: int = 16000) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * int(seconds * sample_rate))
    return path


def fake_binary(tmp_path: Path, body: str) -> str:
    """Writes a stand-in for deep-filter; `body` receives the args as argv."""
    script = tmp_path / "deep-filter"
    script.write_text(f"#!{sys.executable}\nimport shutil, sys\n{body}")
    script.chmod(0o755)
    return str(script)


COPY_INPUT_TO_OUTPUT = """
source = sys.argv[-1]
out_dir = sys.argv[sys.argv.index("-o") + 1]
import os
os.makedirs(out_dir, exist_ok=True)
shutil.copy(source, os.path.join(out_dir, os.path.basename(source)))
"""


def test_remover_returns_denoised_copy_when_binary_succeeds(tmp_path):
    source = write_wav(tmp_path / "voice.wav")
    out_dir = tmp_path / "denoised"
    remover = BackgroundNoiseRemover(
        output_dir=str(out_dir),
        binary=fake_binary(tmp_path, COPY_INPUT_TO_OUTPUT),
    )

    result = remover.remove(str(source))

    assert result == str(out_dir / "voice.wav")
    assert Path(result).exists()


def test_remover_keeps_raw_audio_when_binary_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("src.audio.denoiser.BUNDLED_BINARY", tmp_path / "not-installed")
    monkeypatch.setattr("src.audio.denoiser.shutil.which", lambda name: None)
    source = write_wav(tmp_path / "voice.wav")
    remover = BackgroundNoiseRemover(
        output_dir=str(tmp_path / "denoised"),
        binary=str(tmp_path / "does-not-exist"),
    )

    assert remover.available is False
    assert remover.remove(str(source)) == str(source)


def test_remover_keeps_raw_audio_when_binary_fails(tmp_path):
    source = write_wav(tmp_path / "voice.wav")
    remover = BackgroundNoiseRemover(
        output_dir=str(tmp_path / "denoised"),
        binary=fake_binary(tmp_path, "print('Ill-formed WAVE file', file=sys.stderr)\nsys.exit(1)\n"),
    )

    assert remover.remove(str(source)) == str(source)
    assert not (tmp_path / "denoised" / "voice.wav").exists()


def test_remover_keeps_raw_audio_when_binary_writes_no_output(tmp_path):
    source = write_wav(tmp_path / "voice.wav")
    remover = BackgroundNoiseRemover(
        output_dir=str(tmp_path / "denoised"),
        binary=fake_binary(tmp_path, "sys.exit(0)\n"),
    )

    assert remover.remove(str(source)) == str(source)


def test_processor_replaces_converted_wav_with_denoised_audio(tmp_path):
    source = write_wav(tmp_path / "voice.wav")
    out_dir = tmp_path / "denoised"
    processor = AudioProcessor(
        temp_dir=str(tmp_path),
        deep_filter_binary=fake_binary(
            tmp_path,
            COPY_INPUT_TO_OUTPUT
            + f"""
with open("{out_dir}/voice.wav", "wb") as handle:
    handle.write(b"denoised")
""",
        ),
    )

    result = processor.remove_background_noise(str(source))

    assert result == str(source)
    assert source.read_bytes() == b"denoised"
    assert not out_dir.exists()


def test_processor_keeps_raw_audio_when_remover_is_unavailable(tmp_path):
    source = write_wav(tmp_path / "voice.wav")
    processor = AudioProcessor(
        temp_dir=str(tmp_path),
        deep_filter_binary=str(tmp_path / "missing-binary"),
    )

    assert processor.remove_background_noise(str(source)) == str(source)
    assert source.stat().st_size > 0


def test_processor_skips_remover_when_feature_is_disabled(tmp_path):
    source = write_wav(tmp_path / "voice.wav")
    processor = AudioProcessor(
        temp_dir=str(tmp_path),
        deep_filter_binary=fake_binary(tmp_path, COPY_INPUT_TO_OUTPUT),
        remove_background_noise=False,
    )

    assert processor.remove_background_noise(str(source)) == str(source)
    assert source.read_bytes() == write_wav(tmp_path / "fresh.wav").read_bytes()
