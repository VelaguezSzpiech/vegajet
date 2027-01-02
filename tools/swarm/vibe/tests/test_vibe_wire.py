#!/usr/bin/env python3
"""Encode the actual generic-provider requests captured from Mistral Vibe."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m5n_tok import Tekken
from v15_protocol import encode_v15, is_v15_request, normalize_tools

TOK = Tekken("/srv/dev-bulk/builds/m5n/engine/work/tekken.json")


class CapturedVibeWireTest(unittest.TestCase):
    def test_real_vibe_requests_and_tool_round_trip_history(self):
        path = ROOT / "tests" / "data" / "vibe_wire.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        self.assertEqual(len(records), 2)
        for index, record in enumerate(records, 1):
            query = record["body"]
            with self.subTest(request=index):
                self.assertFalse(is_v15_request(query))
                self.assertTrue(is_v15_request(query, native=True))
                self.assertEqual(query.get("reasoning_effort"), "high")
                tools = normalize_tools(query.get("tools"))
                self.assertIn("bash", [tool["function"]["name"] for tool in tools])
                ids = encode_v15(
                    TOK,
                    query["messages"],
                    tools=tools,
                    effort=query["reasoning_effort"],
                    response_format=query.get("response_format"),
                )
                text = TOK.decode(ids)
                self.assertIn("[AVAILABLE_TOOLS]", text)
                self.assertIn('"name": "bash"', text)
                self.assertIn("[INST]Use the bash tool to run printf probe-ok, then answer PROBE_DONE.[/INST]", text)
                if index == 2:
                    self.assertIn("[TOOL_CALLS]bash[ARGS]", text)
                    self.assertIn("[TOOL_RESULTS]", text)
                    self.assertIn("probe-ok", text)
                    self.assertTrue(text.endswith("[/TOOL_RESULTS]"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
