"""Regression tests for FC unit audio decoding across WAV and legacy PCM."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
import soundfile as sf

from core.processors.unified import FcDuplexView


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _wav(samples: np.ndarray, *, samplerate: int = 16_000, channels: int = 1, subtype: str = "FLOAT") -> bytes:
    if channels == 2:
        samples = np.repeat(samples[:, None], 2, axis=1)
    buffer = io.BytesIO()
    sf.write(buffer, samples, samplerate, format="WAV", subtype=subtype)
    return buffer.getvalue()


def test_decodes_protocol_wav_without_treating_header_as_float_pcm() -> None:
    samples = np.linspace(-0.5, 0.5, 160, dtype=np.float32)
    decoded = FcDuplexView._audio_from_base64(_b64(_wav(samples)))
    assert decoded is not None
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, samples, rtol=0, atol=1e-7)


def test_decodes_protocol_pcm16_wav_as_float32() -> None:
    samples = np.linspace(-0.5, 0.5, 160, dtype=np.float32)
    decoded = FcDuplexView._audio_from_base64(
        _b64(_wav(samples, subtype="PCM_16"))
    )
    assert decoded is not None
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, samples, rtol=0, atol=1e-4)


def test_legacy_raw_float32_pcm_remains_supported() -> None:
    samples = np.linspace(-0.25, 0.25, 64, dtype=np.float32)
    decoded = FcDuplexView._audio_from_base64(_b64(samples.tobytes()))
    assert decoded is not None
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, samples)


@pytest.mark.parametrize(
    ("audio", "message"),
    [
        (_wav(np.zeros(16, dtype=np.float32), samplerate=24_000), "16000 Hz"),
        (_wav(np.zeros(16, dtype=np.float32), channels=2), "mono"),
        (b"not-a-wav-and-not-four-byte-pcm", "neither WAV nor raw float32"),
        (np.array([np.nan], dtype=np.float32).tobytes(), "non-finite"),
    ],
)
def test_rejects_invalid_unit_audio(audio: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FcDuplexView._audio_from_base64(_b64(audio))


def test_streaming_prefill_passes_decoded_wav_to_adapter() -> None:
    samples = np.linspace(-0.2, 0.2, 160, dtype=np.float32)
    observed: dict[str, object] = {}

    class Adapter:
        def streaming_prefill(self, **kwargs):
            observed.update(kwargs)
            return {}

    class ToolCalls:
        def consume_pending_started_events(self):
            return []

        def consume_pending_error_responses(self):
            return []

    view = FcDuplexView.__new__(FcDuplexView)
    view._adapter = Adapter()
    view.tool_call_manager = ToolCalls()
    view._prefill_result = lambda data: data
    from core.schemas.fc_duplex import FcDuplexPrefillRequest

    result = view.streaming_prefill(
        FcDuplexPrefillRequest(audio_data=_b64(_wav(samples)), sample_rate=16_000)
    )
    assert result["tool_events"] == []
    decoded = observed["audio_waveform"]
    assert isinstance(decoded, np.ndarray)
    np.testing.assert_allclose(decoded, samples, rtol=0, atol=1e-7)
