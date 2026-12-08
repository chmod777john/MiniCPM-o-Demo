"""Realtime input audio format shared by gateway and backend."""

from __future__ import annotations

import base64
import math
import sys
from array import array
from typing import Any, Dict, Optional


def extract_audio_base64(payload: Dict[str, Any]) -> Optional[str]:
    for key in ("audio_base64", "audio_data"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value

    audio = payload.get("audio")
    if isinstance(audio, str) and audio:
        return audio
    if isinstance(audio, dict):
        value = audio.get("data") or audio.get("base64") or audio.get("audio_base64")
        if isinstance(value, str) and value:
            return value
    return None


def validate_pcm_audio(encoded: str) -> None:
    """Check a base64 mono float32 PCM unit without decoding a media container."""
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError("Audio must be valid base64") from exc
    if not raw or len(raw) % 4:
        raise ValueError("Audio must contain whole float32 PCM samples")
    if raw[:4] in (b"RIFF", b"RIFX", b"RF64") and raw[8:12] == b"WAVE":
        raise ValueError("Audio must be raw float32 PCM without a WAV header")
    samples = array("f", raw)
    if sys.byteorder == "big":
        samples.byteswap()
    if not all(map(math.isfinite, samples)):
        raise ValueError("Audio samples must be finite")
