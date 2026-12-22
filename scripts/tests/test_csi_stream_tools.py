"""Tests for scripts/csi_stream_tools.py.

Packets and replay rows here are SYNTHETIC; they test the code paths, they
are not measurements. Run with:

    PYTHONPATH=scripts python3 -m unittest discover -s scripts/tests -p "test_csi_stream_tools.py"
"""

import contextlib
import io
import json
import os
import tempfile
import unittest

import csi_stream_tools as cst
from eval_person_count import InputError, Label


def packet(width=128, rssi=-30, seq=0, node=1, magic=cst.CSI_MAGIC):
    header = (magic.to_bytes(4, "little") + bytes([node, 1]) + width.to_bytes(2, "little")
              + (2462).to_bytes(4, "little") + seq.to_bytes(4, "little")
              + bytes([rssi & 0xFF, 0x9C, 0, 0]))
    return header + bytes(2 * width)


def line(t, payload):
    return json.dumps({"t": t, "hex": payload.hex()})


def replay_row(t, energy=1.0, fluct=1.0, energy_bound=10.0, fluct_bound=10.0):
    return {"t": str(t), "energy": str(energy), "energy_bound": str(energy_bound),
            "fluct": str(fluct), "fluct_bound": str(fluct_bound)}


class ParsePacketTest(unittest.TestCase):
    def test_reads_header_fields(self):
        p = cst.parse_packet(packet(width=64, rssi=-75, seq=7, node=3))
        self.assertEqual(p, {"node": 3, "width": 64, "sequence": 7, "rssi": -75})

    def test_positive_rssi_byte_is_read_as_negative_like_the_server(self):
        self.assertEqual(cst.parse_packet(packet(rssi=40))["rssi"], -40)

    def test_rejects_other_magic_and_truncated_packets(self):
        self.assertIsNone(cst.parse_packet(packet(magic=0xC5110002)))
        self.assertIsNone(cst.parse_packet(packet()[:-1]))
        self.assertIsNone(cst.parse_packet(b"\x01\x00"))


class InspectTest(unittest.TestCase):
    def test_reports_widths_rssi_clusters_and_gaps(self):
        lines = [line(0.0, packet(seq=0)), line(0.5, packet(seq=1, width=64, rssi=-76)),
                 line(1.0, packet(seq=3)), line(2.0, packet(seq=4, magic=1))]
        report = cst.inspect(cst.read_recording(lines))
        self.assertEqual(report["packets"], 3)
        self.assertEqual(report["widths"], {64: 1, 128: 2})
        self.assertEqual(report["rssi_5db"], {-80: 1, -30: 2})
        self.assertEqual(report["sequence_gaps"], 1)
        self.assertEqual(report["rate_hz"], 3.0)

    def test_bad_line_and_empty_recording_are_errors(self):
        with self.assertRaises(InputError):
            cst.read_recording(['{"t": 1}'])
        with self.assertRaises(InputError):
            cst.inspect([])


class ScoreTest(unittest.TestCase):
    labels = [Label(0, 20, 0), Label(20, 40, 1)]

    def test_rules_and_margin(self):
        rows = [replay_row(100 + t, energy=e, fluct=f) for t, e, f in
                [(2, 1, 1),    # inside margin, skipped
                 (10, 1, 1),   # empty, correct
                 (12, 1, 20),  # empty, fluct false alarm
                 (30, 20, 1),  # occupied, energy detects
                 (32, 1, 1)]]  # occupied, missed
        energy = cst.score(rows, 100, self.labels, "energy")
        self.assertEqual((energy["scored"], energy["accuracy"]), (4, 0.75))
        either = cst.score(rows, 100, self.labels, "either")
        self.assertEqual(either["empty_false_alarm"], 1)
        self.assertEqual(either["accuracy"], 0.5)
        self.assertEqual(either["baseline"], 0.5)

    def test_errors(self):
        with self.assertRaises(InputError):
            cst.score([replay_row(500)], 0, self.labels, "either")
        with self.assertRaises(InputError):
            cst.score([{"t": "1"}], 0, self.labels, "either")
        with self.assertRaises(InputError):
            cst.score([], 0, self.labels, "magic")


class MainTest(unittest.TestCase):
    def test_score_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec, lab, rep = (os.path.join(tmp, n) for n in ("r.jsonl", "l.csv", "p.csv"))
            with open(rec, "w") as f:
                f.write(line(1000.0, packet()) + "\n")
            with open(lab, "w") as f:
                f.write("# synthetic\nstart_s,end_s,count\n0,30,1\n")
            with open(rep, "w") as f:
                f.write("t,energy,energy_bound,fluct,fluct_bound\n1010,20,10,1,10\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cst.main(["score", rep, rec, lab, "--rule", "energy"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.getvalue())["accuracy"], 1.0)

    def test_missing_file_exits_2(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cst.main(["inspect", "/nonexistent/x.jsonl"]), 2)


if __name__ == "__main__":
    unittest.main()
