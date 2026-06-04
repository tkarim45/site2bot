"""Optional voice input via faster-whisper. Install with: pip install site2bot[voice]"""

from __future__ import annotations

import tempfile

_whisper = None


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        import scipy  # noqa: F401

        return True
    except ImportError:
        return False


def transcribe(sample_rate: int, audio) -> str:
    """Transcribe a (sample_rate, numpy_array) Gradio audio tuple to text."""
    global _whisper
    from faster_whisper import WhisperModel
    from scipy.io.wavfile import write as wav_write

    if _whisper is None:
        _whisper = WhisperModel("small", device="cpu", compute_type="int8_float32")

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        wav_write(tmp.name, sample_rate, audio)
        segments, _ = _whisper.transcribe(tmp.name)
        return " ".join(s.text.strip() for s in segments).strip()
