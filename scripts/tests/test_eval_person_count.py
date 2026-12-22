"""Tests for scripts/record_sensing.py and scripts/eval_person_count.py.

All recordings here are SYNTHETIC rows written by hand; they test the code
paths, they are not measurements. Run with:

    PYTHONPATH=scripts python3 -m unittest discover -s scripts/tests -p "test_eval_person_count.py"
"""

import contextlib
import http.client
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
    row = {"t": t, "status": "ok", "tick": int(t * 2), "presence": count > 0, "count": count}
    if source:
        row["source"] = source
    return row


LABELS = ["start_s,end_s,count,note", "0,10,0,empty", "20,30,1,one person", "40,50,2,two people"]


def frame(**extra):
    payload = {"source": "esp32", "tick": 7, "age_ms": 120.0, "classification": {"presence": True}}
    payload.update(extra)
    return payload


class RowFromPayloadTest(unittest.TestCase):
    def test_frame_with_estimated_persons(self):
        self.assertEqual(rec.row_from_payload(frame(estimated_persons=2), 1.0),
                         {"t": 1.0, "status": "ok", "source": "esp32", "tick": 7, "age_ms": 120.0,
                          "presence": True, "count": 2})

    def test_absent_count_without_presence_means_zero(self):
        # The server leaves estimated_persons out when the count is 0.
        row = rec.row_from_payload(frame(classification={"presence": False}), 1.0)
        self.assertEqual((row["status"], row["count"], row["presence"]), ("ok", 0, False))

    def test_presence_without_a_count_is_not_scored_as_zero(self):
        # e.g. a MediaTek heuristic frame: present, but no count estimated.
        payload = frame(source="mediatek", classifier="mediatek-heuristic", estimated_persons=None)
        row = rec.row_from_payload(payload, 1.0)
        self.assertEqual(row["status"], "no_count")
        self.assertNotIn("count", row)
        self.assertEqual(rec.row_from_payload(frame(), 1.0)["status"], "no_count")

    def test_invalid_counts_become_error_rows(self):
        for bad in (-1, 1.5, "2", True):
            with self.subTest(bad):
                row = rec.row_from_payload(frame(estimated_persons=bad), 1.0)
                self.assertEqual(row["status"], "error")
                self.assertNotIn("count", row)

    def test_stale_no_data_and_garbage(self):
        self.assertEqual(rec.row_from_payload({"status": "stale", "source": "esp32"}, 1.0)["status"],
                         "stale")
        self.assertEqual(rec.row_from_payload({"status": "no data yet"}, 1.0)["status"], "no_data")
        self.assertEqual(rec.row_from_payload([1, 2], 1.0)["status"], "error")
        self.assertEqual(rec.row_from_payload(frame(classification="present"), 1.0)["status"], "error")

    def test_old_frames_are_stale(self):
        row = rec.row_from_payload(frame(age_ms=2500.0, estimated_persons=1), 1.0)
        self.assertEqual((row["status"], row["age_ms"]), ("stale", 2500.0))
        row = rec.row_from_payload(frame(age_ms=2500.0, estimated_persons=1), 1.0, max_age_s=5)
        self.assertEqual(row["status"], "ok")

    def test_network_name_is_not_recorded(self):
        row = rec.row_from_payload(frame(source="wifi:HomeNetwork", estimated_persons=1), 1.0)
        self.assertEqual(row["source"], "wifi")
        self.assertNotIn("HomeNetwork", json.dumps(row))


class CalibratedFieldsTest(unittest.TestCase):
    def test_calibrated_verdict_is_recorded_next_to_the_heuristic(self):
        payload = frame(estimated_persons=1,
                        calibrated_presence_evidence={"presence": False, "person_count": 0})
        row = rec.row_from_payload(payload, 1.0)
        self.assertEqual((row["count"], row["calibrated_presence"], row["calibrated_count"]),
                         (1, False, 0))

    def test_calibrated_fields_survive_a_no_count_row(self):
        payload = frame(calibrated_presence_evidence={"presence": True, "person_count": 2})
        row = rec.row_from_payload(payload, 1.0)
        self.assertEqual((row["status"], row["calibrated_count"]), ("no_count", 2))

    def test_missing_or_malformed_evidence_adds_nothing(self):
        for evidence in (None, "x", {"presence": True}, {"presence": "yes", "person_count": 1},
                         {"presence": True, "person_count": -1}, {"presence": True, "person_count": True}):
            with self.subTest(evidence):
                self.assertEqual(rec.calibrated_fields(evidence), {})


class RecordLoopTest(unittest.TestCase):
    def test_records_until_duration_and_turns_failures_into_rows(self):
        clock = [100.0]
        calls = iter([frame(estimated_persons=1),
                      urllib.error.URLError("refused"),
                      http.client.IncompleteRead(b""),
                      {"status": "stale"}])

        def fetch():
            item = next(calls)
            if isinstance(item, Exception):
                raise item
            return item

        def sleep(seconds):
            clock[0] += seconds

        out = io.StringIO()
        written = rec.record(out, fetch, interval=0.5, duration=2.0,
                             clock=lambda: clock[0], sleep=sleep)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(written, 4)
        self.assertEqual([r["status"] for r in rows], ["ok", "error", "error", "stale"])
        self.assertEqual([r["t"] for r in rows], [100.0, 100.5, 101.0, 101.5])
        self.assertEqual([rows[1]["error"], rows[2]["error"]], ["URLError", "IncompleteRead"])
        self.assertTrue(all(r["interval"] == 0.5 for r in rows))

    def test_main_refuses_to_append_to_an_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "run.jsonl")
            with open(path, "w") as fh:
                fh.write("old session\n")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(rec.main(["--out", path, "--duration", "1"]), 2)
            with open(path) as fh:
                self.assertEqual(fh.read(), "old session\n")


class _Handler(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_GET(self):
        _Handler.seen.append((self.path, self.headers.get("Authorization")))
        if self.path == "/redirect" + rec.LATEST_PATH:
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()
            return
        if self.path != rec.LATEST_PATH:
            self.send_error(404)
            return
        body = json.dumps(frame(estimated_persons=1)).encode()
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
        _Handler.seen.clear()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_fetch_sends_bearer_token_only_when_given(self):
        self.assertEqual(rec.fetch_latest(self.url + "/", "secret-for-test")["estimated_persons"], 1)
        rec.fetch_latest(self.url, None)
        self.assertEqual([auth for _, auth in _Handler.seen], ["Bearer secret-for-test", None])

    def test_http_error_becomes_an_error_row(self):
        row = rec.poll_once(lambda: rec.fetch_latest(self.url + "/missing", None), lambda: 5.0)
        self.assertEqual(row, {"t": 5.0, "status": "error", "error": "HTTP 404"})

    def test_redirects_are_not_followed_with_the_token(self):
        row = rec.poll_once(lambda: rec.fetch_latest(self.url + "/redirect", "secret-for-test"),
                            lambda: 5.0)
        self.assertEqual(row["error"], "HTTP 302")
        self.assertEqual([path for path, _ in _Handler.seen], ["/redirect" + rec.LATEST_PATH])


class ParseLabelsTest(unittest.TestCase):
    def test_parses_sorts_and_skips_comments(self):
        labels = ev.parse_labels(["# a comment", "start_s,end_s,count", "20,30,1", "0,10,0", ""])
        self.assertEqual(labels, [ev.Label(0, 10, 0), ev.Label(20, 30, 1)])

    def test_adjacent_intervals_are_allowed(self):
        self.assertEqual(len(ev.parse_labels(["start_s,end_s,count", "0,10,0", "10,20,1"])), 2)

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
                     '{"t": 1, "status": "ok", "count": -1}', '{"t": 1, "status": "ok", "count": true}',
                     '{"t": true, "status": "ok", "count": 1}', "not json"]:
            with self.subTest(line), self.assertRaises(ev.InputError):
                ev.parse_recording([line])
        with self.assertRaises(ev.InputError):
            ev.parse_recording(["", "  "])

    def test_sorts_by_time(self):
        rows = ev.parse_recording([json.dumps(ok(5, 1)), json.dumps(ok(1, 0))])
        self.assertEqual([r["t"] for r in rows], [1, 5])


def full_run():
    return [ok(t, 0) for t in range(0, 10)] + [ok(t, 1) for t in range(20, 30)] + \
           [ok(t, 2) for t in range(40, 50)]


class EvaluateTest(unittest.TestCase):
    def test_perfect_run(self):
        report = ev.evaluate(full_run(), ev.parse_labels(LABELS))
        self.assertEqual(report["poll_interval_s"], 1)
        self.assertEqual((report["rows_scored"], report["rows_expected"]), (30, 30))
        self.assertEqual((report["exact_accuracy"], report["presence_accuracy"], report["mae"]),
                         (1.0, 1.0, 0.0))
        self.assertEqual((report["missing_rate"], report["low_coverage_intervals"]), (0.0, 0))
        self.assertFalse(report["simulated_source"])

    def test_errors_confusion_and_unlabelled_rows(self):
        rows = [ok(0, 0), ok(1, 1),            # label 0: one right, one false positive
                ok(15, 3),                     # in a gap: not scored
                ok(20, 1), ok(21, 2),          # label 1: one right, one over by 1
                ok(40, 4)]                     # label 2: over by 2, lands in the 3+ column
        report = ev.evaluate(rows, ev.parse_labels(LABELS), interval=1)
        self.assertEqual((report["rows_labelled"], report["rows_scored"]), (5, 5))
        self.assertEqual(report["exact_accuracy"], 0.4)
        # labels 0,0,1,1,2: tie between 0 and 1, the smaller wins
        self.assertEqual((report["baseline_count"], report["baseline_accuracy"]), (0, 0.4))
        self.assertEqual(report["presence_accuracy"], 0.8)
        self.assertEqual(report["mae"], 0.8)
        self.assertEqual(report["mean_error"], 0.8)
        self.assertEqual(report["confusion"], {"0": {"0": 1, "1": 1}, "1": {"1": 1, "2": 1},
                                               "2": {"3+": 1}})
        self.assertEqual(report["per_count"]["1"], {"rows": 2, "exact_accuracy": 0.5, "mae": 0.5})

    def test_rows_without_a_count_are_missing_not_scored(self):
        rows = full_run()
        rows[0] = {"t": 0, "status": "stale", "source": "esp32"}
        rows[1] = {"t": 1, "status": "no_count", "source": "mediatek", "presence": True}
        report = ev.evaluate(rows, ev.parse_labels(LABELS))
        self.assertEqual((report["rows_labelled"], report["rows_not_ok"], report["rows_scored"]),
                         (30, 2, 28))
        self.assertEqual(report["missing_rate"], round(2 / 30, 4))

    def test_an_interval_without_rows_counts_as_missing(self):
        rows = [ok(t, 0) for t in range(0, 10)]  # nothing recorded for the later labels
        report = ev.evaluate(rows, ev.parse_labels(LABELS))
        self.assertEqual(report["exact_accuracy"], 1.0)
        self.assertEqual(report["missing_rate"], round(1 - 10 / 30, 4))
        self.assertEqual(report["low_coverage_intervals"], 2)
        self.assertEqual([iv["coverage"] for iv in report["intervals"]], [1.0, 0.0, 0.0])
        self.assertIn("WARNING: interval 20.0-30.0 s has 0.0% coverage", ev.format_report(report))

    def test_label_beyond_the_recording_is_flagged(self):
        labels = ev.parse_labels(["start_s,end_s,count", "0,10,0", "10,100,1"])
        report = ev.evaluate([ok(t, 0) for t in range(0, 10)] + [ok(t, 1) for t in range(10, 20)],
                             labels)
        self.assertEqual(report["intervals"][1]["coverage"], round(10 / 90, 4))
        self.assertEqual(report["low_coverage_intervals"], 1)

    def test_a_timeout_gap_is_measured_by_time(self):
        rows = [ok(t, 0) for t in (0, 1, 2, 8, 9)]  # 5 s gap after a slow request
        report = ev.evaluate(rows, ev.parse_labels(["start_s,end_s,count", "0,10,0"]))
        self.assertEqual(report["rows_scored"], 5)
        self.assertEqual(report["missing_rate"], 0.5)

    def test_recorded_interval_beats_the_median_when_requests_time_out(self):
        # 60 s of 2 s timeouts, then 10 s of good rows, polled every 0.5 s.
        rows = [{"t": float(t), "status": "error", "interval": 0.5} for t in range(0, 60, 2)]
        rows += [dict(ok(60 + i * 0.5, 0), interval=0.5) for i in range(20)]
        labels = ev.parse_labels(["start_s,end_s,count", "0,100,0"])
        report = ev.evaluate(rows, labels)
        self.assertEqual(report["poll_interval_s"], 0.5)
        self.assertEqual(report["missing_rate"], 0.9)  # 20 of 200 expected rows

    def test_surplus_rows_in_one_interval_do_not_hide_gaps_in_another(self):
        labels = ev.parse_labels(["start_s,end_s,count", "0,10,0", "20,30,0"])
        rows = [ok(i * 0.5, 0) for i in range(20)] + [ok(20.0, 0)]  # 2x rows, then almost none
        report = ev.evaluate(rows, labels, interval=1)
        self.assertEqual(report["missing_rate"], 0.45)  # (10 + 1) of 20 covered

    def test_interval_shorter_than_margin_is_reported(self):
        labels = ev.parse_labels(["start_s,end_s,count", "0,10,0", "20,21,1"])
        report = ev.evaluate([ok(t, 0) for t in range(0, 22)], labels, margin=2)
        self.assertEqual(report["short_intervals"], 1)
        self.assertIn("not longer than the 2 s margin", ev.format_report(report))

    def test_interval_boundaries_and_margin(self):
        labels = ev.parse_labels(["start_s,end_s,count", "0,10,0", "10,20,1"])
        rows = [ok(0, 0), ok(2, 0), ok(9.99, 0), ok(10, 1), ok(12, 1), ok(20, 5)]
        report = ev.evaluate(rows, labels, margin=2, interval=1)
        # 0 and 10 fall inside the margin, 20 is past the end (intervals are [start+margin, end)).
        self.assertEqual(report["rows_scored"], 3)  # 2, 9.99 and 12
        self.assertEqual(report["exact_accuracy"], 1.0)
        with self.assertRaises(ev.InputError):
            ev.evaluate(rows, labels, margin=-1)

    def test_times_are_relative_to_the_first_row(self):
        rows = [ok(1_700_000_000 + t, 0) for t in range(0, 10)]
        self.assertEqual(ev.evaluate(rows, ev.parse_labels(LABELS))["rows_scored"], 10)

    def test_presence_accuracy_uses_the_recorded_presence(self):
        rows = [dict(ok(t, 0), presence=True) for t in range(0, 10)]
        report = ev.evaluate(rows, ev.parse_labels(LABELS))
        self.assertEqual((report["exact_accuracy"], report["presence_accuracy"]), (1.0, 0.0))

    def test_simulated_source_is_flagged_even_on_unscored_rows(self):
        for extra in ({"t": 15, "status": "ok", "count": 0, "source": "simulated"},
                      {"t": 5, "status": "stale", "source": "mediatek:simulated"}):
            with self.subTest(extra):
                report = ev.evaluate(full_run() + [extra], ev.parse_labels(LABELS))
                self.assertTrue(report["simulated_source"])
                self.assertIn("not a hardware measurement", ev.format_report(report))

    def test_rows_without_a_source_are_flagged(self):
        report = ev.evaluate([ok(t, 0, source=None) for t in range(0, 10)], ev.parse_labels(LABELS))
        self.assertEqual(report["ok_rows_without_source"], 10)
        self.assertIn("provenance is unknown", ev.format_report(report))

    def test_nothing_to_score(self):
        rows = [{"t": 0, "status": "stale"}, {"t": 1, "status": "stale"}]
        report = ev.evaluate(rows, ev.parse_labels(LABELS))
        self.assertIsNone(report["exact_accuracy"])
        self.assertIn("nothing to score", ev.format_report(report))

    def test_single_row_needs_an_explicit_interval(self):
        with self.assertRaises(ev.InputError):
            ev.evaluate([ok(0, 0)], ev.parse_labels(LABELS))
        self.assertEqual(ev.evaluate([ok(0, 0)], ev.parse_labels(LABELS), interval=1)["rows_scored"], 1)

    def test_text_report_has_confusion_table(self):
        report = ev.evaluate(full_run(), ev.parse_labels(LABELS))
        text = ev.format_report(report)
        self.assertIn("exact count accuracy: 100.0% (always answering 0: 33.3%)", text)
        self.assertIn("label      0      1      2     3+", text)


class SelectDetectorTest(unittest.TestCase):
    def test_calibrated_detector_scores_the_field_model(self):
        rows = [dict(ok(t, 1), calibrated_presence=False, calibrated_count=0) for t in range(0, 10)]
        rows.append({"t": 10, "status": "no_count", "presence": True, "calibrated_count": 0,
                     "calibrated_presence": False})
        labels = ev.parse_labels(["start_s,end_s,count", "0,11,0"])
        heuristic = ev.evaluate(ev.select_detector(rows, "heuristic"), labels)
        calibrated = ev.evaluate(ev.select_detector(rows, "calibrated"), labels)
        self.assertEqual((heuristic["exact_accuracy"], heuristic["rows_scored"]), (0.0, 10))
        self.assertEqual((calibrated["exact_accuracy"], calibrated["rows_scored"]), (1.0, 11))

    def test_rows_without_calibrated_fields_are_missing_for_that_detector(self):
        rows = [ok(t, 0) for t in range(0, 10)]
        selected = ev.select_detector(rows, "calibrated")
        self.assertTrue(all(r["status"] == "no_calibrated" and "count" not in r for r in selected))
        report = ev.evaluate(selected, ev.parse_labels(["start_s,end_s,count", "0,10,0"]))
        self.assertEqual((report["rows_scored"], report["missing_rate"]), (0, 1.0))

    def test_unknown_detector(self):
        with self.assertRaises(ev.InputError):
            ev.select_detector([ok(0, 0)], "radar")


class MainTest(unittest.TestCase):
    def test_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            recording = os.path.join(tmp, "run.jsonl")
            labels = os.path.join(tmp, "labels.csv")
            with open(recording, "w") as fh:
                fh.write("".join(json.dumps(r) + "\n" for r in full_run()))
            with open(labels, "w") as fh:
                fh.write("\n".join(LABELS) + "\n")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(ev.main([recording, labels, "--margin", "0", "--json"]), 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual((report["exact_accuracy"], report["detector"]), (1.0, "heuristic"))
            with open(labels, "w") as fh:
                fh.write("bad header\n")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main([recording, labels]), 2)


if __name__ == "__main__":
    unittest.main()
