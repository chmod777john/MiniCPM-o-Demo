"""Narrow protocol and PCM checks for the isolated fake Worker."""

import base64
import ast
from array import array as array_type
import json
import math
import pathlib
import sys
import struct
from typing import Any
import unittest


MODULE_PATH = pathlib.Path(__file__).with_name("fake_realtime_worker.py")
SOURCE = ast.parse(MODULE_PATH.read_text())
FUNCTIONS = {
    node.name: node for node in SOURCE.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
}
helpers = {"array": array_type, "base64": base64, "math": math, "sys": sys, "json": json,
           "Any": Any, "SAMPLE_RATE": 24_000, "AUDIO_SECONDS": 0.5}
exec(compile(ast.Module(body=[FUNCTIONS["make_audio_b64"], FUNCTIONS["_metadata"],
                          FUNCTIONS["_protocol_input_id"], FUNCTIONS["_processing_event"]], type_ignores=[]),
              str(MODULE_PATH), "exec"), helpers)


class FakeRealtimeWorkerTests(unittest.TestCase):
    def test_audio_is_playable_length_float32_mono_pcm(self):
        decoded = base64.b64decode(helpers["make_audio_b64"](), validate=True)
        samples = len(decoded) // struct.calcsize("<f")
        self.assertEqual(len(decoded) % 4, 0)
        self.assertEqual(samples, 12_000)
        values = struct.unpack("<8f", decoded[:32])
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in values))
        self.assertGreater(max(abs(value) for value in struct.unpack("<1000f", decoded[4000:8000])), 0.01)

    def test_metadata_contains_no_payload_or_text(self):
        frame = {"type": "input.append", "input": {"audio": "SECRET_AUDIO", "text": "SECRET_TEXT"}}
        frame_type, size = helpers["_metadata"](frame)
        self.assertEqual(frame_type, "input.append")
        self.assertGreater(size, 0)
        # The function returns only classification and byte count, not serialized content.
        self.assertEqual(len(helpers["_metadata"](frame)), 2)

    def test_nested_input_id_is_used_for_output_correlation(self):
        nested = {"type": "input.append", "input": {"input_id": "unit-17", "audio": "SECRET_AUDIO"}}
        self.assertEqual(helpers["_protocol_input_id"](nested), "unit-17")
        top_level = {"type": "input.append", "input_id": "legacy-2", "input": {"audio": "SECRET_AUDIO"}}
        self.assertEqual(helpers["_protocol_input_id"](top_level), "legacy-2")

    def test_processing_span_is_joinable_by_input_and_stage(self):
        start = 1_000_000
        end = 1_200_000
        event = helpers["_processing_event"](
            "processing_end", session_id="fake-session", input_key="local-3",
            protocol_input_id="", input_seq=3, stage="listen", configured_ms=200.0,
            mono_ns=end, start_mono_ns=start,
        )
        self.assertEqual(event["input_key"], "local-3")
        self.assertEqual(event["input_seq"], 3)
        self.assertEqual(event["stage"], "listen")
        self.assertEqual(event["start_mono_ns"], start)
        self.assertEqual(event["elapsed_ns"], 200_000)
        self.assertEqual(event["configured_ms"], 200.0)


if __name__ == "__main__":
    unittest.main()
