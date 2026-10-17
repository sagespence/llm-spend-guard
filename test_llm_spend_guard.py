"""Offline tests for llm_spend_guard. No HTTP, no API key needed.

Run: python3 -B test_llm_spend_guard.py
"""

import contextlib
import errno
import http.client
import io
import json
import math
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
import urllib.request
import warnings
from unittest import mock

import llm_spend_guard as g

NOW = time.mktime((2026, 3, 10, 12, 0, 0, 0, 0, -1))
OK_RESPONSE = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}],
               "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}


def local(day: int, hour: int, minute: int = 0, second: int = 0) -> float:
    """Epoch seconds for 2026-03-<day> at the given local time."""
    return time.mktime((2026, 3, day, hour, minute, second, 0, 0, -1))


def write_prices(path: str) -> None:
    """Write the test price table: m-test $1/$10 per 1M, m-test-001 $2/$20, m-cheap $0/$0."""
    with open(path, "w") as handle:
        json.dump({"models": {
            "m-test": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 10.0},
            "m-test-001": {"input_per_1m_usd": 2.0, "output_per_1m_usd": 20.0},
            "m-cheap": {"input_per_1m_usd": 0.0, "output_per_1m_usd": 0.0},
        }}, handle)


class Base(unittest.TestCase):
    """Gives each test a temp dir, a price table, a ledger path and a counting fake transport."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = os.path.join(self.tmp.name, "ledger.jsonl")
        self.prices = os.path.join(self.tmp.name, "prices.json")
        write_prices(self.prices)
        self.cfg = g.Config(api_key="test-placeholder", daily_cap_usd=1.0,
                            ledger_path=self.ledger, rollover_hour=3, prices_path=self.prices)
        self.fake = g._FakeTransport()

    def inject(self, *lines: str) -> None:
        """Write raw lines into the ledger."""
        with open(self.ledger, "w") as handle:
            handle.write("".join(line + "\n" for line in lines))

    def rows(self):
        """Parsed ledger rows."""
        with open(self.ledger) as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def final_rows(self):
        """Ledger rows that are not pending."""
        return [row for row in self.rows() if row.get("status") != "pending"]

    def spent(self) -> float:
        """Estimated spend for the test day."""
        return g.day_spend(self.ledger, NOW, 3)

    def go(self, clock=None, **kwargs):
        """Call the guard with the fake transport."""
        kwargs.setdefault("transport", self.fake)
        return g.call("hello", model="m-test", config=self.cfg,
                      clock=clock or (lambda: NOW), **kwargs)

    def reserve(self) -> float:
        """The reserved estimate for go(): 5 input bytes plus the default output allowance."""
        return 5 / 1e6 * 1.0 + g.DEFAULT_RESERVE_OUTPUT_TOKENS / 1e6 * 10.0


class CapTests(Base):
    def test_over_cap_refused_before_transport(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_exactly_at_cap_refused(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 1.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_reserve_that_would_cross_cap_is_refused(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 1.0 - self.reserve() / 2}))
        with self.assertRaises(g.CapExceeded):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_reserve_that_fits_exactly_is_allowed(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.5}))
        self.cfg.daily_cap_usd = 0.5 + self.reserve()
        self.go()
        self.assertEqual(self.fake.calls, 1)

    def test_under_cap_allowed(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.5}))
        self.go()
        self.assertEqual(self.fake.calls, 1)

    def test_zero_cap_refuses_every_call(self):
        self.cfg.daily_cap_usd = 0.0
        with self.assertRaises(g.CapExceeded):
            self.go()

    def test_refusal_writes_no_ledger_row(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()
        self.assertEqual(len(self.rows()), 1)

    def test_cap_exit_code_through_cli(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 5.0}))
        env = {"GEMINI_API_KEY": "x", "LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_PRICES": self.prices}
        with contextlib.redirect_stderr(io.StringIO()):
            code = g.main(["-m", "m-test", "hi"], environ=env, transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 3)
        self.assertEqual(self.fake.calls, 0)

    def test_small_cap_printed_with_precision(self):
        self.cfg.daily_cap_usd = 0.001
        with self.assertRaises(g.CapExceeded) as ctx:
            self.go()
        self.assertIn("$0.001 cap", str(ctx.exception))
        self.assertEqual(g.format_usd(1.0), "$1.00")
        self.assertEqual(g.format_usd(0.0), "$0.00")
        self.assertEqual(g.format_usd(0.0042), "$0.0042")


class PendingRowTests(Base):
    """Every attempted call is counted exactly once, whatever happens after the send."""

    def test_success_writes_pending_then_final_and_counts_once(self):
        result = self.go()
        rows = self.rows()
        self.assertEqual([row["status"] for row in rows], ["pending", "ok"])
        self.assertEqual(rows[0]["call_id"], rows[1]["call_id"])
        self.assertAlmostEqual(rows[0]["est_cost_usd"], self.reserve())
        self.assertEqual(rows[0]["token_source"], "reserve_estimate")
        self.assertEqual(rows[1]["epoch"], rows[0]["epoch"])
        self.assertAlmostEqual(self.spent(), result["est_cost_usd"])

    def test_unfinalised_pending_row_counts_at_its_estimate(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.7, "status": "pending",
                                "call_id": "killed"}))
        self.assertAlmostEqual(self.spent(), 0.7)
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 5.0, "status": "pending",
                                "call_id": "killed"}))
        with self.assertRaises(g.CapExceeded):
            self.go()

    def test_final_row_supersedes_pending_even_when_lower(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.9, "status": "pending", "call_id": "a"}),
                    json.dumps({"epoch": NOW, "est_cost_usd": 0.1, "status": "ok", "call_id": "a"}),
                    json.dumps({"epoch": NOW, "est_cost_usd": 0.2}))
        self.assertAlmostEqual(self.spent(), 0.3)

    def test_billed_error_rows_count(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 5.0, "status": "error:EMPTY_RESPONSE",
                                "call_id": "e"}))
        with self.assertRaises(g.CapExceeded):
            self.go()

    def assert_counted(self, transport, token=None, cost=None):
        """Run one call that fails after the send and check it is counted once."""
        with self.assertRaises(g.UpstreamError) as ctx:
            self.go(transport=transport)
        if token:
            self.assertEqual(ctx.exception.token, token)
        rows = self.rows()
        self.assertEqual(len(rows), 2, rows)
        self.assertEqual(rows[0]["status"], "pending")
        self.assertTrue(rows[1]["status"].startswith("error:"))
        want = self.reserve() if cost is None else cost
        self.assertAlmostEqual(self.spent(), want)
        os.unlink(self.ledger)

    def test_odd_responses_are_counted(self):
        def returning(value):
            return lambda url, payload, key, timeout: value

        def raising(exc):
            def transport(url, payload, key, timeout):
                raise exc
            return transport

        self.assert_counted(returning([1, 2]), "MALFORMED_RESPONSE")
        self.assert_counted(returning(None), "MALFORMED_RESPONSE")
        self.assert_counted(returning("text"), "MALFORMED_RESPONSE")
        self.assert_counted(raising(RuntimeError("boom")), "UPSTREAM_OUTAGE")
        self.assert_counted(raising(http.client.IncompleteRead(b"{", 10)), "UPSTREAM_OUTAGE")
        self.assert_counted(raising(g.TransportError(None, "read timed out")), "UPSTREAM_OUTAGE")
        # An HTTP error status is not billed per the provider's billing page: counted at $0.
        self.assert_counted(raising(g.TransportError(503, "overloaded")), "UPSTREAM_OUTAGE", cost=0.0)

    def test_keyboard_interrupt_during_send_is_counted(self):
        def interrupted(url, payload, key, timeout):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.go(transport=interrupted)
        self.assertEqual([row["status"] for row in self.rows()], ["pending", "error:INTERRUPTED"])
        self.assertAlmostEqual(self.spent(), self.reserve())

    def test_bad_token_counts_fall_back_to_char_estimate(self):
        for bad in ("abc", None, float("nan"), float("inf"), 10 ** 400, -5, True, 1.5):
            with self.subTest(bad=bad):
                self.fake.response = {"candidates": [{"content": {"parts": [{"text": "abcdefgh"}]}}],
                                      "usageMetadata": {"promptTokenCount": bad,
                                                        "candidatesTokenCount": 5}}
                result = self.go()
                final = self.final_rows()[-1]
                self.assertEqual(final["token_source"], "char_estimate")
                self.assertTrue(final["usage_invalid"])
                self.assertGreater(final["est_cost_usd"], 0)
                self.assertTrue(math.isfinite(result["est_cost_usd"]))
                self.go()  # the ledger is still readable afterwards
                os.unlink(self.ledger)

    def test_negative_output_count_does_not_lock_the_ledger(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": "x"}]}}],
                              "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": -1000000}}
        self.go()
        self.fake.response = OK_RESPONSE
        self.go()
        self.assertTrue(all(row["est_cost_usd"] >= 0 for row in self.rows()))

    def test_non_string_text_part_is_ignored_not_fatal(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": 5}, {"text": "hi"}]}}],
                              "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}}
        self.assertEqual(self.go()["text"], "hi")

    def test_urllib_transport_wraps_incomplete_read(self):
        class Body:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                raise http.client.IncompleteRead(b"{\"cand", 400)

        with mock.patch.object(urllib.request, "urlopen", return_value=Body()):
            with self.assertRaises(g.TransportError) as ctx:
                g.urllib_transport("https://example.invalid/x", {}, "k", 1.0)
        self.assertIsNone(ctx.exception.status)
        self.assertEqual(g.classify_failure(ctx.exception.message, None)[1], "UPSTREAM_OUTAGE")


class LedgerWriteTests(Base):
    def test_disk_full_refuses_before_sending(self):
        def disk_full(fd, data):
            raise OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(g, "_write_all", disk_full):
            with self.assertRaises(g.LedgerWriteError):
                self.go()
        self.assertEqual(self.fake.calls, 0)
        self.assertEqual(os.path.getsize(self.ledger), 0)

    def test_partial_write_is_rolled_back(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.1}))
        size = os.path.getsize(self.ledger)

        def half_then_full(fd, data):
            os.write(fd, data[: len(data) // 2])
            raise OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(g, "_write_all", half_then_full):
            with self.assertRaises(g.LedgerWriteError):
                self.go()
        self.assertEqual(os.path.getsize(self.ledger), size)
        self.go()  # still readable

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root ignores file modes")
    def test_read_only_ledger_refuses_before_sending(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.1}))
        os.chmod(self.ledger, 0o444)
        with self.assertRaises(g.LedgerWriteError):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_final_row_failure_keeps_pending_and_warns(self):
        real = g._write_all
        calls = {"n": 0}

        def fail_second(fd, data):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            real(fd, data)
        with mock.patch.object(g, "_write_all", fail_second):
            result = self.go()
        self.assertIn("reserved estimate", result["ledger_warning"])
        self.assertEqual([row["status"] for row in self.rows()], ["pending"])
        self.assertAlmostEqual(self.spent(), self.reserve())

    def test_ledger_write_failed_exit_code_through_cli(self):
        env = {"GEMINI_API_KEY": "x", "LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_PRICES": self.prices}
        err = io.StringIO()
        with mock.patch.object(g, "_write_all", side_effect=OSError(errno.ENOSPC, "full")), \
                contextlib.redirect_stderr(err):
            code = g.main(["-m", "m-test", "hi"], environ=env, transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 3)
        self.assertIn("LEDGER_WRITE_FAILED", err.getvalue())
        self.assertEqual(self.fake.calls, 0)

    def test_no_fcntl_warns_and_still_works(self):
        with mock.patch.object(g, "fcntl", None), mock.patch.object(g, "_LOCK_WARNED", False), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.go()
        self.assertTrue(any("locking is unavailable" in str(w.message) for w in caught))
        self.assertEqual(self.fake.calls, 1)


def _concurrent_worker(ledger: str, prices: str, sent: str, reserve_tokens: int, barrier) -> None:
    """One process: wait at the barrier, then make one guarded call with a 0.5 s transport."""
    cfg = g.Config(api_key="t", daily_cap_usd=1.0, ledger_path=ledger, prices_path=prices,
                   reserve_output_tokens=reserve_tokens)

    def slow(url, payload, key, timeout):
        fd = os.open(sent, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.write(fd, b"x\n")
        os.close(fd)
        time.sleep(0.5)
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": reserve_tokens}}

    barrier.wait()
    try:
        g.call("hello", model="m-test", config=cfg, transport=slow)
    except g.CapExceeded:
        pass


@unittest.skipIf(g.fcntl is None, "ledger locking needs fcntl")
class ConcurrencyTests(unittest.TestCase):
    def run_race(self, reserve_tokens: int, processes: int = 20) -> int:
        """Start processes at once against one ledger. Output: number of calls sent."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger, prices, sent = (os.path.join(tmp, name) for name in
                                    ("ledger.jsonl", "prices.json", "sent"))
            write_prices(prices)
            ctx = multiprocessing.get_context("spawn")
            barrier = ctx.Barrier(processes)
            procs = [ctx.Process(target=_concurrent_worker,
                                 args=(ledger, prices, sent, reserve_tokens, barrier))
                     for _ in range(processes)]
            for proc in procs:
                proc.start()
            for proc in procs:
                proc.join(60)
                self.assertEqual(proc.exitcode, 0)
            count = 0
            if os.path.exists(sent):
                with open(sent) as handle:
                    count = len(handle.read().splitlines())
            per_call = 5 / 1e6 + reserve_tokens / 1e6 * 10.0
            self.assertLessEqual(g.day_spend(ledger, time.time(), 3), 1.0 + 1e-9)
            self.assertAlmostEqual(g.day_spend(ledger, time.time(), 3), count * per_call)
            return count

    def test_parallel_calls_never_exceed_what_fits(self):
        # $0.60 per call, $1.00 cap: one fits. $0.30 per call: three fit.
        self.assertEqual(self.run_race(60000), 1)
        self.assertEqual(self.run_race(30000), 3)


class CorruptLedgerTests(Base):
    def test_garbage_line_refused(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.1}), "not json at all")
        with self.assertRaises(g.LedgerCorrupt):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_old_corrupt_line_still_refused(self):
        self.inject("{broken", json.dumps({"epoch": NOW, "est_cost_usd": 0.1}))
        with self.assertRaises(g.LedgerCorrupt):
            self.go()

    def test_non_record_shapes_refused(self):
        for bad in ('[1, 2]', '{"epoch": "x", "est_cost_usd": 1}', '{"epoch": 1}',
                    '{"epoch": 1, "est_cost_usd": -1}', '{"epoch": 1, "est_cost_usd": true}',
                    '{"epoch": 1, "est_cost_usd": NaN}', '{"epoch": 1, "est_cost_usd": Infinity}',
                    '{"epoch": 1' + '0' * 400 + ', "est_cost_usd": 1}',
                    '{"epoch": 1, "est_cost_usd": 1, "call_id": 7}',
                    '{"epoch": 1, "est_cost_usd": 1, "status": null}'):
            with self.subTest(bad=bad[:60]):
                self.inject(bad)
                with self.assertRaises(g.LedgerCorrupt):
                    self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_huge_epoch_is_a_one_line_error_through_cli(self):
        self.inject('{"epoch": 1' + '0' * 400 + ', "est_cost_usd": 1}')
        env = {"GEMINI_API_KEY": "x", "LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_PRICES": self.prices}
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = g.main(["-m", "m-test", "hi"], environ=env, transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 3)
        self.assertNotIn("Traceback", err.getvalue())
        self.assertEqual(len(err.getvalue().strip().splitlines()), 1)

    def test_blank_lines_and_missing_file_are_fine(self):
        self.inject("", json.dumps({"epoch": NOW, "est_cost_usd": 0.1}), "")
        self.go()
        os.unlink(self.ledger)
        self.go()
        self.assertEqual(self.fake.calls, 2)

    def test_corrupt_exit_code_is_3(self):
        self.assertEqual(g.LedgerCorrupt.exit_code, 3)
        self.assertEqual(g.LedgerCorrupt.token, "LEDGER_CORRUPT")


class RolloverTests(Base):
    def test_day_start_boundaries(self):
        boundary = local(10, 3)
        self.assertEqual(g.day_start(boundary - 1, 3), local(9, 3))
        self.assertEqual(g.day_start(boundary, 3), boundary)
        self.assertEqual(g.day_start(local(10, 23), 3), boundary)

    def test_row_before_rollover_not_counted_after(self):
        before = local(10, 2, 59, 59)
        self.inject(json.dumps({"epoch": before, "est_cost_usd": 5.0}))
        # One second before the boundary the row still counts: call refused.
        with self.assertRaises(g.CapExceeded):
            self.go(clock=lambda: local(10, 2, 59, 59))
        # At the boundary the budget day has revolved: call allowed.
        self.go(clock=lambda: local(10, 3))
        self.assertEqual(self.fake.calls, 1)

    def test_row_at_boundary_is_counted(self):
        self.inject(json.dumps({"epoch": local(10, 3), "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go(clock=lambda: local(10, 3, 0, 1))

    def test_custom_rollover_hour(self):
        self.assertEqual(g.day_start(local(10, 5), 6), local(9, 6))
        self.assertEqual(g.day_start(local(10, 7), 6), local(10, 6))

    def test_future_stamped_row_counts(self):
        self.inject(json.dumps({"epoch": NOW + 3600, "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()


class LedgerFormatTests(Base):
    def test_row_fields(self):
        self.go(label="unit")
        row = self.final_rows()[0]
        for key in ("call_id", "epoch", "ts", "label", "model_requested", "model_reported",
                    "price_model", "prompt_tokens", "output_tokens", "total_tokens",
                    "est_cost_usd", "day_est_usd", "token_source", "cost_note", "status"):
            self.assertIn(key, row)
        self.assertEqual(row["epoch"], NOW)
        self.assertEqual(row["ts"], time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(NOW)))
        self.assertEqual(row["label"], "unit")
        self.assertEqual(row["model_requested"], "m-test")
        self.assertEqual((row["prompt_tokens"], row["output_tokens"], row["total_tokens"]), (10, 5, 15))
        self.assertEqual(row["token_source"], "usage_metadata")
        self.assertEqual(row["status"], "ok")
        self.assertIn("ESTIMATED", row["cost_note"])

    def test_row_cost_is_the_priced_usage(self):
        self.go()
        self.assertAlmostEqual(self.final_rows()[0]["est_cost_usd"], 10 / 1e6 * 1.0 + 5 / 1e6 * 10.0)

    def test_two_lines_per_call_valid_json(self):
        self.go()
        self.go()
        with open(self.ledger) as handle:
            lines = handle.read().splitlines()
        self.assertEqual(len(lines), 4)
        for line in lines:
            json.loads(line)

    def test_day_total_accumulates(self):
        self.go()
        first = self.final_rows()[0]["est_cost_usd"]
        result = self.go()
        self.assertAlmostEqual(result["day_est_usd"], first * 2, places=9)
        self.assertAlmostEqual(self.spent(), first * 2, places=9)

    def test_thinking_tokens_count_as_output(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": "x"}]}}],
                              "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20,
                                                "thoughtsTokenCount": 30}}
        result = self.go()
        self.assertEqual(result["tokens"], {"prompt": 100, "output": 50, "total": 150})
        self.assertAlmostEqual(result["est_cost_usd"], 100 / 1e6 * 1.0 + 50 / 1e6 * 10.0)


class ReportedModelTests(Base):
    def test_unknown_when_no_model_version(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": "x"}]}}],
                              "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}}
        result = self.go()
        self.assertEqual(result["model_reported"], "UNKNOWN")
        self.assertEqual(self.final_rows()[0]["model_reported"], "UNKNOWN")
        self.assertEqual(result["model_requested"], "m-test")

    def test_reported_read_from_response_not_requested(self):
        self.fake.response = dict(self.fake.response, modelVersion="served-by-something-else")
        result = self.go()
        self.assertEqual(result["model_reported"], "served-by-something-else")
        self.assertEqual(self.final_rows()[0]["model_reported"], "served-by-something-else")

    def test_dearer_reported_model_raises_the_price(self):
        self.fake.response = dict(self.fake.response, modelVersion="m-test-001")
        self.fake.response["usageMetadata"] = {"promptTokenCount": 100_000, "candidatesTokenCount": 0}
        result = self.go()
        self.assertAlmostEqual(result["est_cost_usd"], 0.2)  # m-test-001 input price
        self.assertEqual(result["price_model"], "m-test-001")

    def test_cheaper_reported_model_cannot_lower_the_price(self):
        self.fake.response = dict(self.fake.response, modelVersion="m-cheap")
        self.fake.response["usageMetadata"] = {"promptTokenCount": 100_000, "candidatesTokenCount": 0}
        result = self.go()
        self.assertAlmostEqual(result["est_cost_usd"], 0.1)  # m-test price, not $0
        self.assertEqual(result["price_model"], "m-test")

    def test_missing_usage_is_estimated_not_zero(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": "abcdefgh"}]}}]}
        self.go()
        row = self.final_rows()[0]
        self.assertEqual(row["token_source"], "char_estimate")
        self.assertGreater(row["total_tokens"], 0)


class CostMathTests(unittest.TestCase):
    def test_estimate(self):
        prices = {"m": {"input": 1.0, "output": 10.0}}
        self.assertAlmostEqual(g.estimate_cost(prices, "m", 1000, 500), 0.001 + 0.005)
        self.assertAlmostEqual(g.estimate_cost(prices, "m", 0, 0), 0.0)
        self.assertAlmostEqual(g.estimate_cost(prices, "m", 2_000_000, 1_000_000), 12.0)

    def test_unknown_model_fails_closed(self):
        with self.assertRaises(g.BadInput):
            g.estimate_cost({"m": {"input": 1.0, "output": 1.0}}, "other", 1, 1)

    def test_invalid_token_counts_rejected(self):
        for bad in (-1, True, 1.5, 10 ** 400):
            with self.subTest(bad=bad), self.assertRaises(g.BadInput):
                g.estimate_cost({"m": {"input": 1.0, "output": 1.0}}, "m", bad, 0)

    def test_overflowing_product_is_clamped_not_infinite(self):
        cost = g.estimate_cost({"m": {"input": 1e308, "output": 1e308}}, "m", 10 ** 9, 10 ** 9)
        self.assertTrue(math.isfinite(cost))

    def test_shipped_price_table_loads_and_is_labelled(self):
        table = g.load_prices(g.PRICES_PATH)
        self.assertIn("gemini-2.5-pro", table)
        self.assertIn("gemini-2.5-flash", table)
        with open(g.PRICES_PATH) as handle:
            self.assertIn("PLACEHOLDER", json.load(handle)["_note"])

    def test_malformed_price_tables(self):
        for body in ('{"models": {"m": {"input_per_1m_usd": "free"}}}',
                     '{"models": {"m": {"input_per_1m_usd": 1' + '0' * 400 + ', "output_per_1m_usd": 1}}}',
                     '{"models": {"m": {"input_per_1m_usd": -1, "output_per_1m_usd": 1}}}',
                     '[]'):
            with self.subTest(body=body[:50]), tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "p.json")
                with open(path, "w") as handle:
                    handle.write(body)
                with self.assertRaises(g.BadInput):
                    g.load_prices(path)


class ClassifyTests(unittest.TestCase):
    def test_table(self):
        quota = ("You exceeded your current quota, please check your plan and billing details. "
                 "For more information on this error, head to: "
                 "https://ai.google.dev/gemini-api/docs/rate-limits.")
        cases = [
            ("Service Unavailable", 503, (5, "UPSTREAM_OUTAGE")),
            ("HTTP 500 internal", None, (5, "UPSTREAM_OUTAGE")),
            ("The request timed out", None, (5, "UPSTREAM_OUTAGE")),
            ("RESOURCE_EXHAUSTED rate limit", 429, (5, "UPSTREAM_RATE_LIMIT")),
            ("429 Too Many Requests", None, (5, "UPSTREAM_RATE_LIMIT")),
            (quota, 429, (5, "UPSTREAM_RATE_LIMIT")),
            ('{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "' + quota + '"}}',
             None, (5, "UPSTREAM_RATE_LIMIT")),
            ("billing account disabled", 403, (6, "BAD_INPUT")),
            ("Your prepayment credits are depleted", 429, (4, "BALANCE_DEPLETED")),
            ("Your prepaid credits are depleted", 429, (4, "BALANCE_DEPLETED")),
            ("credit balance is zero", 429, (4, "BALANCE_DEPLETED")),
            ("Payment Required", 402, (4, "BALANCE_DEPLETED")),
            ("502 from load balancer", None, (5, "UPSTREAM_OUTAGE")),
            ("IncompleteRead(404 bytes read, 12 more expected)", None, (5, "UPSTREAM_OUTAGE")),
            ("model not found", 404, (6, "BAD_INPUT")),
            ("API key not valid", 400, (6, "BAD_INPUT")),
            ("no candidates in response", None, (5, "EMPTY_RESPONSE")),
            ("something unrecognised", None, (5, "UPSTREAM_OUTAGE")),
        ]
        for message, status, want in cases:
            with self.subTest(message=message[:50]):
                self.assertEqual(g.classify_failure(message, status), want)

    def test_billing_word_alone_is_not_a_balance_problem(self):
        self.assertNotEqual(g.classify_failure("check your billing details", 429)[0], 4)
        self.assertNotEqual(g.classify_failure("429 Too Many Requests")[0], 4)


class UpstreamFailureTests(Base):
    def test_http_error_maps_and_is_logged_at_zero(self):
        self.fake.error = g.TransportError(503, "overloaded")
        with self.assertRaises(g.UpstreamError) as ctx:
            self.go()
        self.assertEqual(ctx.exception.exit_code, 5)
        final = self.final_rows()[0]
        self.assertEqual(final["status"], "error:UPSTREAM_OUTAGE")
        self.assertEqual(final["token_source"], "http_error")
        self.assertEqual(final["est_cost_usd"], 0.0)

    def test_balance_depleted_exit_4(self):
        self.fake.error = g.TransportError(429, "Your prepayment credits are depleted")
        with self.assertRaises(g.UpstreamError) as ctx:
            self.go()
        self.assertEqual(ctx.exception.exit_code, 4)

    def test_empty_response_is_failure_but_logged_and_billed(self):
        self.fake.response = {"candidates": [], "usageMetadata": {"promptTokenCount": 10}}
        with self.assertRaises(g.UpstreamError) as ctx:
            self.go()
        self.assertEqual(ctx.exception.token, "EMPTY_RESPONSE")
        final = self.final_rows()[0]
        self.assertEqual(final["status"], "error:EMPTY_RESPONSE")
        self.assertEqual(final["prompt_tokens"], 10)
        self.assertGreater(final["est_cost_usd"], 0)


class BadInputTests(Base):
    def test_empty_prompt(self):
        with self.assertRaises(g.BadInput):
            g.call("   ", model="m-test", config=self.cfg, transport=self.fake)
        self.assertEqual(self.fake.calls, 0)

    def test_missing_key(self):
        self.cfg.api_key = ""
        with self.assertRaises(g.BadInput):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_unknown_model(self):
        with self.assertRaises(g.BadInput):
            g.call("hi", model="not-priced", config=self.cfg, transport=self.fake)
        self.assertEqual(self.fake.calls, 0)

    def test_model_name_cannot_inject_path(self):
        with self.assertRaises(g.BadInput):
            g.call("hi", model="m-test/../x", config=self.cfg, transport=self.fake)

    def test_negative_or_bad_cap_in_config_object_refused(self):
        for bad in (-1.0, float("nan"), float("inf"), True, "1"):
            with self.subTest(bad=bad):
                self.cfg.daily_cap_usd = bad
                with self.assertRaises(g.BadInput):
                    self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_config_from_env_defaults_and_errors(self):
        cfg = g.Config.from_env({})
        self.assertEqual((cfg.daily_cap_usd, cfg.rollover_hour, cfg.ledger_path,
                          cfg.reserve_output_tokens),
                         (1.0, 3, "./spend-ledger.jsonl", g.DEFAULT_RESERVE_OUTPUT_TOKENS))
        self.assertEqual(cfg.api_key, "")
        for bad in ({"LLM_SPEND_DAILY_CAP_USD": "abc"}, {"LLM_SPEND_DAILY_CAP_USD": "-1"},
                    {"LLM_SPEND_DAILY_CAP_USD": "1e400"}, {"LLM_SPEND_DAILY_CAP_USD": "nan"},
                    {"LLM_SPEND_DAY_ROLLOVER_HOUR": "24"}, {"LLM_SPEND_DAY_ROLLOVER_HOUR": "x"},
                    {"LLM_SPEND_RESERVE_OUTPUT_TOKENS": "-1"},
                    {"LLM_SPEND_RESERVE_OUTPUT_TOKENS": "x"}):
            with self.subTest(bad=bad), self.assertRaises(g.BadInput):
                g.Config.from_env(bad)

    def test_key_read_from_gemini_api_key_only(self):
        cfg = g.Config.from_env({"GEMINI_API_KEY": " abc ", "GOOGLE_API_KEY": "other"})
        self.assertEqual(cfg.api_key, "abc")
        self.assertEqual(g.Config.from_env({"GOOGLE_API_KEY": "other"}).api_key, "")

    def test_repr_does_not_print_the_key(self):
        cfg = g.Config(api_key="secret-key-value-123")
        self.assertNotIn("secret-key-value-123", repr(cfg))
        self.assertIn("daily_cap_usd", repr(cfg))

    def test_huge_price_is_a_one_line_error_through_cli(self):
        with open(self.prices, "w") as handle:
            handle.write('{"models": {"m-test": {"input_per_1m_usd": 1' + '0' * 400
                         + ', "output_per_1m_usd": 1}}}')
        env = {"GEMINI_API_KEY": "x", "LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_PRICES": self.prices}
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = g.main(["-m", "m-test", "hi"], environ=env, transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 6)
        self.assertNotIn("Traceback", err.getvalue())
        self.assertEqual(self.fake.calls, 0)


class WireTests(Base):
    def env(self):
        """Environment for CLI tests."""
        return {"GEMINI_API_KEY": "x", "LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_PRICES": self.prices}

    def test_payload_and_url(self):
        seen = {}

        def spy(url, payload, key, timeout):
            seen.update(url=url, payload=payload, key=key)
            return OK_RESPONSE

        g.call("hello", model="m-test", system="be brief", config=self.cfg, transport=spy,
               clock=lambda: NOW)
        self.assertTrue(seen["url"].endswith("/m-test:generateContent"))
        self.assertNotIn(seen["key"], seen["url"])
        self.assertEqual(seen["payload"]["contents"][0]["parts"][0]["text"], "hello")
        self.assertEqual(seen["payload"]["systemInstruction"]["parts"][0]["text"], "be brief")

    def test_cli_success_prints_text_and_estimated_line(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = g.main(["-m", "m-test", "hi"], environ=self.env(), transport=self.fake,
                          clock=lambda: NOW)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "ok")
        self.assertIn("ESTIMATED", err.getvalue())
        self.assertIn("reported=fake-model-version", err.getvalue())

    def test_status_command(self):
        self.inject(json.dumps({"epoch": NOW, "est_cost_usd": 0.25}),
                    json.dumps({"epoch": NOW, "est_cost_usd": 0.5, "status": "pending", "call_id": "p"}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = g.main(["--status"], environ={"LLM_SPEND_LEDGER": self.ledger}, clock=lambda: NOW)
        self.assertEqual(code, 0)
        self.assertIn("$0.75", out.getvalue())
        self.assertIn("1 unfinalised", out.getvalue())
        self.assertIn("ESTIMATED", out.getvalue())

    def test_status_shows_small_cap(self):
        out = io.StringIO()
        env = {"LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_DAILY_CAP_USD": "0.004"}
        with contextlib.redirect_stdout(out):
            g.main(["--status"], environ=env, clock=lambda: NOW)
        self.assertIn("$0.004 cap", out.getvalue())

    def test_no_prompt_on_a_terminal_exits_6_without_reading(self):
        class Tty(io.StringIO):
            def isatty(self):
                return True

            def read(self, *args):
                raise AssertionError("must not block on a terminal")
        err = io.StringIO()
        with mock.patch.object(sys, "stdin", Tty()), contextlib.redirect_stderr(err):
            code = g.main(["-m", "m-test"], environ=self.env(), transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 6)
        self.assertIn("usage", err.getvalue())
        self.assertEqual(self.fake.calls, 0)

    def test_prompt_from_piped_stdin(self):
        with mock.patch.object(sys, "stdin", io.StringIO("piped prompt")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = g.main(["-m", "m-test"], environ=self.env(), transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 0)

    def test_usage_error_exits_2(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            g.main(["--no-such-flag"])
        self.assertEqual(ctx.exception.code, 2)


class SelftestTests(unittest.TestCase):
    def test_selftest_passes(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = g.selftest()
        self.assertEqual(code, 0)
        self.assertIn("12/12", out.getvalue())

    def test_module_copy_is_separate_and_patched(self):
        copy = g._module_copy("_test_copy", enforce_cap=lambda spent, reserve, cap: None)
        copy.enforce_cap(99.0, 1.0, 1.0)  # must NOT raise in the copy
        with self.assertRaises(g.CapExceeded):
            g.enforce_cap(99.0, 1.0, 1.0)
        with self.assertRaises(AttributeError):
            g._module_copy("_test_copy2", no_such_function=None)


if __name__ == "__main__":
    unittest.main()
