"""Worker/runtime protocol constants shared by worker and gateway layers."""

from __future__ import annotations

from typing import Dict, List


API_PROTOCOL_VERSION = "5"
"""公开 Realtime API 的现行协议版本（见 docs/fc-duplex/semantic-realtime-api-v5.md）。"""

BACKEND_FATAL_FIELD = "backend_fatal"
"""Internal session.closed and worker health flag requesting worker removal."""

API_INPUT_MODES = ("audio", "video", "omni")
"""公开audio/video,omni为历史URL别名;Worker内部input_mode仍为audio/omni。"""

DEFAULT_WORKER_CAPABILITIES: List[str] = [
    "chat",
    "streaming",
    "half_duplex_audio",
    "audio_duplex",
    "omni_duplex",
]

REQUEST_CAPABILITY_MAP: Dict[str, str] = {
    "chat": "chat",
    "streaming": "streaming",
    "chat_ws": "streaming",
    "half_duplex_audio": "half_duplex_audio",
    "audio_duplex": "audio_duplex",
    "omni_duplex": "omni_duplex",
    "duplex": "omni_duplex",
}


def capability_for_request(request_type: str) -> str:
    return REQUEST_CAPABILITY_MAP.get(request_type, request_type)
