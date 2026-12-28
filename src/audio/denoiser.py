import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_BINARIES = ("deep-filter", "deepFilter")

# Written by ./run_install_deep_filter.sh and preferred over a PATH entry, so
# the daemon uses the version the repo installed.
BUNDLED_BINARY = Path(__file__).resolve().parents[2] / "bin" / "deep-filter"

# The release binary ships the DeepFilterNet3 model, so no download is needed
# at runtime and the daemon stays offline.
DEFAULT_TIMEOUT_SECONDS = 900.0


class BackgroundNoiseRemover:
    """Removes background noise with DeepFilterNet3 before transcription.

    DeepFilterNet3 is the open-source speech enhancement model from
    https://github.com/Rikorose/DeepFilterNet (MIT/Apache-2.0). Its CLI reads
    and writes WAV, so it runs directly on the 16 kHz mono file that ffmpeg
    already produced.

    Noise removal is an enhancement, not a requirement. When the binary is
    missing or fails, the original audio is returned and the message is still
    transcribed; the log states why the degradation happened.
    """

    def __init__(
        self,
        output_dir: str,
        binary: Optional[str] = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ):
        assert output_dir, "Output directory for denoised audio must be set"
        assert timeout_seconds > 0, "Timeout must be positive"

        self._output_dir = Path(output_dir)
        self._timeout = timeout_seconds
        self._binary = self._resolve_binary(binary)

        if self._binary is None:
            logger.warning(
                "DeepFilterNet binary not found (%s). Background noise removal is disabled; "
                "install it with ./run_install_deep_filter.sh or set paths.deep_filter_binary",
                binary or " / ".join(DEFAULT_BINARIES),
            )
            return

        logger.info("Background noise removal ready: %s", self._binary)

    @property
    def available(self) -> bool:
        return self._binary is not None

    def remove(self, audio_path: str) -> str:
        """Return a denoised WAV next to the input, or the input path on failure."""
        assert audio_path, "Audio path must be set"
        if self._binary is None:
            return audio_path

        input_path = Path(audio_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Audio not found: {input_path}")

        self._output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._output_dir / input_path.name

        cmd = [self._binary, "-o", str(self._output_dir), str(input_path)]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self._timeout
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning(
                "Background noise removal failed for %s (%s); transcribing the raw audio",
                input_path.name,
                exc,
            )
            return audio_path

        if result.returncode != 0 or not output_path.exists():
            logger.warning(
                "Background noise removal failed for %s (exit %s: %s); transcribing the raw audio",
                input_path.name,
                result.returncode,
                (result.stderr or "").strip()[-300:],
            )
            output_path.unlink(missing_ok=True)
            return audio_path

        logger.debug("Removed background noise: %s", output_path)
        return str(output_path)

    def _resolve_binary(self, configured: Optional[str]) -> Optional[str]:
        assert configured != "", "Configured binary must be a path or a name, not an empty string"

        if configured:
            path = Path(configured).expanduser()
            if path.is_file():
                return str(path)
            logger.warning(
                "Configured deep-filter binary does not exist: %s; searching PATH", configured
            )

        if BUNDLED_BINARY.is_file():
            return str(BUNDLED_BINARY)

        for name in DEFAULT_BINARIES:
            found = shutil.which(name)
            if found:
                return found

        return None
