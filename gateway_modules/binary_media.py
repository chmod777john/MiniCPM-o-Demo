"""Version 1 binary input.append adapter for the realtime Gateway."""

import base64
import ctypes
import ctypes.util
from functools import lru_cache
import json
import struct
import sys

MAGIC = b"O5M1"
PCM = "pcm_f32le"
OPUS = "opus"
SAMPLE_RATE = 16000
UNIT_SAMPLES = SAMPLE_RATE
OPUS_FRAME_SAMPLES = 320
MAX_IMAGE_BYTES = 16 * 1024 * 1024
PREFIX = struct.Struct("!4sIII")


@lru_cache(maxsize=1)
def _load_opus():
    try:
        lib = ctypes.CDLL(ctypes.util.find_library("opus") or "libopus.so.0")
    except OSError:
        return None
    lib.opus_decoder_create.argtypes = (ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    lib.opus_decoder_create.restype = ctypes.c_void_p
    lib.opus_decoder_destroy.argtypes = (ctypes.c_void_p,)
    lib.opus_decoder_destroy.restype = None
    lib.opus_decode_float.argtypes = (
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
    )
    lib.opus_decode_float.restype = ctypes.c_int
    return lib


class BinaryMedia:
    def __init__(self):
        self.lib = _load_opus()
        self.decoder = None
        self.ready = False

    @property
    def codecs(self):
        return [PCM, OPUS] if self.lib is not None else [PCM]

    def close(self):
        if self.decoder:
            self.lib.opus_decoder_destroy(self.decoder)
            self.decoder = None

    def _decode_opus(self, payload):
        if self.lib is None:
            raise ValueError("Opus decoder unavailable")
        if not self.decoder:
            error = ctypes.c_int()
            self.decoder = self.lib.opus_decoder_create(SAMPLE_RATE, 1, ctypes.byref(error))
            if not self.decoder or error.value != 0:
                raise ValueError("Cannot initialize Opus decoder")
        samples = (ctypes.c_float * UNIT_SAMPLES)()
        offset = 0
        for frame in range(UNIT_SAMPLES // OPUS_FRAME_SAMPLES):
            if offset + 2 > len(payload):
                raise ValueError("Missing Opus packet length")
            size = struct.unpack_from("!H", payload, offset)[0]
            offset += 2
            if not 1 <= size <= 1275 or offset + size > len(payload):
                raise ValueError("Invalid Opus packet length")
            output = ctypes.byref(samples, frame * OPUS_FRAME_SAMPLES * ctypes.sizeof(ctypes.c_float))
            written = self.lib.opus_decode_float(
                self.decoder, payload[offset:offset + size], size,
                ctypes.cast(output, ctypes.POINTER(ctypes.c_float)), OPUS_FRAME_SAMPLES, 0,
            )
            if written != OPUS_FRAME_SAMPLES:
                raise ValueError("Expected a 20 ms Opus packet")
            offset += size
        if offset != len(payload):
            raise ValueError("Unexpected data after the Opus packets")
        if sys.byteorder == "big":
            return struct.pack("<16000f", *samples)
        return bytes(samples)

    def decode(self, data):
        if not self.ready or len(data) < PREFIX.size:
            raise ValueError("Binary input requires a ready realtime session")
        magic, header_size, audio_size, image_size = PREFIX.unpack_from(data)
        if (magic != MAGIC or not 1 <= header_size <= 1024
                or not 1 <= audio_size <= 64000 or image_size > MAX_IMAGE_BYTES
                or len(data) != PREFIX.size + header_size + audio_size + image_size):
            raise ValueError("Invalid binary input envelope")
        audio_start = PREFIX.size + header_size
        image_start = audio_start + audio_size
        header = json.loads(data[PREFIX.size:audio_start].decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("Invalid binary input metadata")
        codec = header.get("audio_codec")
        input_id = header.get("input_id")
        slices = header.get("max_slice_nums")
        force_listen = header.get("force_listen", False)
        if (not isinstance(input_id, str) or not 1 <= len(input_id) <= 128
                or (slices is not None and (type(slices) is not int or not 1 <= slices <= 9))
                or type(force_listen) is not bool):
            raise ValueError("Invalid binary input metadata")
        audio = data[audio_start:image_start]
        if codec == OPUS:
            audio = self._decode_opus(audio)
        elif codec != PCM or audio_size != UNIT_SAMPLES * 4:
            raise ValueError("Expected one second of Float32 PCM or Opus")
        payload = {
            "input_id": input_id, "sample_rate": SAMPLE_RATE,
            "audio_base64": base64.b64encode(audio).decode("ascii"),
        }
        if image_size:
            payload["video_frames"] = [base64.b64encode(data[image_start:]).decode("ascii")]
        if slices is not None:
            payload["max_slice_nums"] = slices
        if force_listen:
            payload["force_listen"] = True
        return {"type": "input.append", "input": payload}
