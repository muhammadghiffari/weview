"""Tests for scripts/record_sensing.py and scripts/eval_person_count.py.

All recordings here are SYNTHETIC rows written by hand; they test the code
paths, they are not measurements. Run with:

    PYTHONPATH=scripts python3 -m unittest discover -s scripts/tests -p "test_eval_person_count.py"
"""

import contextlib
import http.server
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error

import eval_person_count as ev
import record_sensing as rec


def ok(t, count, source="esp32"):
    return {"t": t, "status": "ok", "source": source, "tick": int(t * 2), "presence": count > 0,
            "count": count}


LABELS = ["start_s,end_s,count,note", "0,10,0,empty", "20,30,1,one person", "40,50,2,two people"]


class RowFromPayloadTest(unittest.TestCase):
    def test_frame_with_estimated_persons(self):
        payload = {"source": "esp32", "tick": 7, "classification": {"presence": True},
                   "estimated_persons": 2}
        self.assertEqual(rec.row_from_payload(payload, 1.0),
                         {"t": 1.0, "status": "ok", "source": "esp32", "tick": 7,
                          "presence": True, "count": 2})

    def test_missing_estimated_persons_means_zero(self):
        # The server leaves estimated_persons out when the count is 0.
        row = rec.row_from_payload({"source": "esp32", "classification": {"presence": False}}, 1.0)
        self.assertEqual((row["status"], row["count"], row["presence"]), ("ok", 0, False))

    def test_stale_no_data_and_garbage(self):
        self.assertEqual(rec.row_from_payload({"status": "stale", "source": "esp32"}, 1.0)["status"],
                         "stale")
        self.assertEqual(rec.row_from_payload({"status": "no data yet"}, 1.0)["status"], "no_data")
        self.assertEqual(rec.row_from_payload([1, 2], 1.0)["status"], "error")

    def test_negative_or_non_integer_count_is_zero(self):
        for bad in (-1, 1.5, "2", None):
            row = rec.row_from_payload({"classification": {}, "estimated_persons": bad}, 1.0)
            self.assertEqual(row["count"], 0, bad)


class RecordLoopTest(unittest.TestCase):
    def test_records_until_duration_and_turns_failures_into_rows(self):
        clock = [100.0]
        calls = iter([{"classification": {"presence": True}, "estimated_persons": 1},
                      urllib.error.URLError("refused"),
                      {"status": "stale"}])

        def fetch():
            item = next(calls)
            if isinstance(item, Exception):
                raise item
            return item

        def sleep(seconds):
            clock[0] += seconds

        out = io.StringIO()
        written = rec.record(out, fetch, interval=0.5, duration=1.5,
                             clock=lambda: clock[0], sleep=sleep)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(written, 3)
        self.assertEqual([r["status"] for r in rows], ["ok", "error", "stale"])
        self.assertEqual([r["t"] for r in rows], [100.0, 100.5, 101.0])
        self.assertEqual(rows[1]["error"], "URLError")


class _Handler(http.server.BaseHTTPRequestHandler):
    seen_auth = []

    def do_GET(self):
        _Handler.seen_auth.append(self.headers.get("Authorization"))
        if self.path != rec.LATEST_PATH:
            self.send_error(404)
            return
        body = json.dumps({"source": "esp32", "tick": 3, "classification": {"presence": True},
                           "estimated_persons": 1}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class FetchLatestTest(unittest.TestCase):
    def setUp(self):
        self.server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        _Handler.seen_auth.clear()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_fetch_sends_bearer_token_only_when_given(self):
        self.assertEqual(rec.fetch_latest(self.url + "/", "secret-for-test")["estimated_persons"], 1)
        rec.fetch_latest(self.url, None)
        self.assertEqual(_Handler.seen_auth, ["Bearer secret-for-test", None])

    def test_http_error_becomes_an_error_row(self):
        row = rec.poll_once(lambda: rec.fetch_latest(self.url + "/missing", None), lambda: 5.0)
        self.assertEqual(row, {"t": 5.0, "status": "error", "error": "HTTP 404"})


class ParseLabelsTest(unittest.TestCase):
    def test_parses_sorts_and_skips_comments(self):
        labels = ev.parse_labels(["# a comment", "start_s,end_s,count", "20,30,1", "0,10,0", ""])
        self.assertEqual(labels, [ev.Label(0, 10, 0), ev.Label(20, 30, 1)])

    def test_rejects_bad_files(self):
        bad = {
            "empty": [],
            "header": ["from,to,n", "0,1,0"],
            "no rows": ["start_s,end_s,count"],
            "short": ["start_s,end_s,count", "0,1"],
            "not numbers": ["start_s,end_s,count", "a,1,0"],
            "float count": ["start_s,end_s,count", "0,1,1.5"],
            "reversed": ["start_s,end_s,count", "5,1,0"],
            "negative": ["start_s,end_s,count", "0,1,-1"],
            "overlap": ["start_s,end_s,count", "0,10,0", "5,15,1"],
        }
        for name, lines in bad.items():
            with self.subTest(name), self.assertRaises(ev.InputError):
                ev.parse_labels(lines)


class ParseRecordingTest(unittest.TestCase):
    def test_rejects_rows_without_time_status_or_count(self):
        for line in ['{"status": "ok", "count": 1}', '{"t": 1}', '{"t": 1, "status": "ok"}',
                     '{"t": 1, "status": "ok", "count": -1}', "not json"]:
            with self.subTest(line), self.assertRaises(ev.InputError):
                ev.parse_recording([line])
        with self.assertRaises(ev.InputError):
            ev.parse_recording(["", "  "])

    def test_sorts_by_time(self):
        rows = ev.parse_recording([json.dumps(ok(5, 1)), json.dumps(ok(1, 0))])
        self.assertEqual([r["t"] for r in rows], [1, 5])


class EvaluateTest(unittest.TestCase):
    def test_perfect_run(self):
        rows = [ok(t, 0) for t in range(0, 10)] + [ok(t, 1) for t in range(20, 30)] + \
               [ok(t, 2) for t in range(40, 50)]
        report = ev.evaluate(rows, ev.parse_labels(LABELS))
        self.assertEqual(report["rows_scored"], 30)
        self.assertEqual((report["exact_accuracy"], report["presence_accuracy"], report["mae"]),
                         (1.0, 1.0, 0.0))
        self.assertFalse(report["simulated_source"])

    def test_errors_confusion_and_unlabelled_rows(self):
        rows = [ok(0, 0), ok(1, 1),            # label 0: one right, one false positive
                ok(15, 3),                     # in a gap: not scored
                ok(20, 1), ok(21, 2),          # label 1: one right, one over by 1
                ok(40, 4)]                     # label 2: over by 2, lands in the 3+ column
        report = ev.evaluate(rows, ev.parse_labels(LABELS))
        self.assertEqual(report["rows_labelled"], 5)
        self.assertEqual(report["rows_scored"], 5)
        self.assertEqual(report["exact_accuracy"], 0.4)
        self.assertEqual(report["presence_accuracy"], 0.8)
        self.assertEqual(report["mae"], 0.8)
        self.assertEqual(report["mean_error"], 0.8)
        self.assertEqual(report["confusion"], {"0": {"0": 1, "1": 1}, "1": {"1": 1, "2": 1},
                                               "2": {"3+": 1}})
        self.assertEqual(report["per_count"]["1"], {"rows": 2, "exact_accuracy": 0.5, "mae": 0.5})

    def test_missing_rows_are_counted_not_scored(self):
        rows = [ok(0, 0), {"t": 1, "status": "stale"}, {"t": 2, "status": "error"}, ok(3, 0)]
        report = ev.evaluate(rows, ev.parse_labels(LABELS))
        self.assertEqual((report["rows_labelled"], report["rows_missing"], report["rows_scored"]),
                         (4, 2, 2))
        self.assertEqual(report["missing_rate"], 0.5)

    def test_margin_skips_the_start_of_each_interval(self):
        rows = [ok(t, 1) for t in range(0, 10)]  # wrong for the first label
        report = ev.evaluate(rows, ev.parse_labels(LABELS), margin=8)
        self.assertEqual(report["rows_scored"], 2)
        with self.assertRaises(ev.InputError):
            ev.evaluate(rows, ev.parse_labels(LABELS), margin=-1)

    def test_times_are_relative_to_the_first_row(self):
        rows = [ok(1_700_000_000 + t, 0) for t in range(0, 10)]
        self.assertEqual(ev.evaluate(rows, ev.parse_labels(LABELS))["rows_scored"], 10)

    def test_simulated_source_is_flagged_in_report_and_text(self):
        report = ev.evaluate([ok(0, 0, source="simulated")], ev.parse_labels(LABELS))
        self.assertTrue(report["simulated_source"])
        self.assertIn("not a hardware measurement", ev.format_report(report))

    def test_nothing_to_score(self):
        report = ev.evaluate([{"t": 0, "status": "stale"}], ev.parse_labels(LABELS))
        self.assertIsNone(report["exact_accuracy"])
        self.assertIn("nothing to score", ev.format_report(report))

    def test_text_report_has_confusion_table(self):
        report = ev.evaluate([ok(0, 0), ok(20, 2)], ev.parse_labels(LABELS))
        text = ev.format_report(report)
        self.assertIn("exact count accuracy: 50.0%", text)
        self.assertIn("label      0      1      2     3+", text)


class MainTest(unittest.TestCase):
    def test_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            recording = os.path.join(tmp, "run.jsonl")
            labels = os.path.join(tmp, "labels.csv")
            with open(recording, "w") as fh:
                fh.write(json.dumps(ok(0, 0)) + "\n" + json.dumps(ok(1, 0)) + "\n")
            with open(labels, "w") as fh:
                fh.write("\n".join(LABELS) + "\n")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(ev.main([recording, labels, "--margin", "0", "--json"]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["exact_accuracy"], 1.0)
            with open(labels, "w") as fh:
                fh.write("bad header\n")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main([recording, labels]), 2)


if __name__ == "__main__":
    unittest.main()
