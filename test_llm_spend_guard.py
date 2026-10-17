"""Offline tests for llm_spend_guard. No HTTP, no API key needed.

Run: python3 -B test_llm_spend_guard.py
"""

import contextlib
import io
import json
import os
import tempfile
import time
import unittest

import llm_spend_guard as g

NOW = time.mktime((2026, 3, 10, 12, 0, 0, 0, 0, -1))


def local(day: int, hour: int, minute: int = 0, second: int = 0) -> float:
    """Epoch seconds for 2026-03-<day> at the given local time."""
    return time.mktime((2026, 3, day, hour, minute, second, 0, 0, -1))


class Base(unittest.TestCase):
    """Gives each test a temp dir, a price table, a ledger path and a counting fake transport."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = os.path.join(self.tmp.name, "ledger.jsonl")
        self.prices = os.path.join(self.tmp.name, "prices.json")
        with open(self.prices, "w") as handle:
            json.dump({"models": {
                "m-test": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 10.0},
                "m-test-001": {"input_per_1m_usd": 2.0, "output_per_1m_usd": 20.0},
            }}, handle)
        self.cfg = g.Config(api_key="test-placeholder", daily_cap_usd=1.0,
                            ledger_path=self.ledger, rollover_hour=3, prices_path=self.prices)
        self.fake = g._FakeTransport()

    def plant(self, *lines: str) -> None:
        """Write raw lines into the ledger."""
        with open(self.ledger, "w") as handle:
            handle.write("".join(line + "\n" for line in lines))

    def rows(self):
        """Parsed ledger rows."""
        with open(self.ledger) as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def go(self, clock=None, **kwargs):
        """Call the guard with the fake transport."""
        return g.call("hello", model="m-test", config=self.cfg, transport=self.fake,
                      clock=clock or (lambda: NOW), **kwargs)


class CapTests(Base):
    def test_over_cap_refused_before_transport(self):
        self.plant(json.dumps({"epoch": NOW, "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_exactly_at_cap_refused(self):
        self.plant(json.dumps({"epoch": NOW, "est_cost_usd": 1.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_under_cap_allowed(self):
        self.plant(json.dumps({"epoch": NOW, "est_cost_usd": 0.5}))
        self.go()
        self.assertEqual(self.fake.calls, 1)

    def test_refusal_writes_no_ledger_row(self):
        self.plant(json.dumps({"epoch": NOW, "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()
        self.assertEqual(len(self.rows()), 1)

    def test_cap_exit_code_through_cli(self):
        self.plant(json.dumps({"epoch": NOW, "est_cost_usd": 5.0}))
        env = {"GEMINI_API_KEY": "x", "LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_PRICES": self.prices}
        with contextlib.redirect_stderr(io.StringIO()):
            code = g.main(["-m", "m-test", "hi"], environ=env, transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 3)
        self.assertEqual(self.fake.calls, 0)


class CorruptLedgerTests(Base):
    def test_garbage_line_refused(self):
        self.plant(json.dumps({"epoch": NOW, "est_cost_usd": 0.1}), "not json at all")
        with self.assertRaises(g.LedgerCorrupt):
            self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_old_corrupt_line_still_refused(self):
        self.plant("{broken", json.dumps({"epoch": NOW, "est_cost_usd": 0.1}))
        with self.assertRaises(g.LedgerCorrupt):
            self.go()

    def test_non_record_shapes_refused(self):
        for bad in ('[1, 2]', '{"epoch": "x", "est_cost_usd": 1}', '{"epoch": 1}',
                    '{"epoch": 1, "est_cost_usd": -1}', '{"epoch": 1, "est_cost_usd": true}',
                    '{"epoch": 1, "est_cost_usd": NaN}'):
            with self.subTest(bad=bad):
                self.plant(bad)
                with self.assertRaises(g.LedgerCorrupt):
                    self.go()
        self.assertEqual(self.fake.calls, 0)

    def test_blank_lines_and_missing_file_are_fine(self):
        self.plant("", json.dumps({"epoch": NOW, "est_cost_usd": 0.1}), "")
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
        self.plant(json.dumps({"epoch": before, "est_cost_usd": 5.0}))
        # One second before the boundary the row still counts: call refused.
        with self.assertRaises(g.CapExceeded):
            self.go(clock=lambda: local(10, 2, 59, 59))
        # At the boundary the budget day has revolved: call allowed.
        self.go(clock=lambda: local(10, 3))
        self.assertEqual(self.fake.calls, 1)

    def test_row_at_boundary_is_counted(self):
        self.plant(json.dumps({"epoch": local(10, 3), "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go(clock=lambda: local(10, 3, 0, 1))

    def test_custom_rollover_hour(self):
        self.assertEqual(g.day_start(local(10, 5), 6), local(9, 6))
        self.assertEqual(g.day_start(local(10, 7), 6), local(10, 6))

    def test_future_stamped_row_counts(self):
        self.plant(json.dumps({"epoch": NOW + 3600, "est_cost_usd": 5.0}))
        with self.assertRaises(g.CapExceeded):
            self.go()


class LedgerFormatTests(Base):
    def test_row_fields(self):
        self.go(label="unit")
        row = self.rows()[0]
        for key in ("epoch", "ts", "label", "model_requested", "model_evidenced", "prompt_tokens",
                    "output_tokens", "total_tokens", "est_cost_usd", "day_est_usd", "cost_note",
                    "status"):
            self.assertIn(key, row)
        self.assertEqual(row["epoch"], NOW)
        self.assertEqual(row["ts"], time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(NOW)))
        self.assertEqual(row["label"], "unit")
        self.assertEqual(row["model_requested"], "m-test")
        self.assertEqual((row["prompt_tokens"], row["output_tokens"], row["total_tokens"]), (10, 5, 15))
        self.assertEqual(row["status"], "ok")
        self.assertIn("ESTIMATED", row["cost_note"])

    def test_one_line_per_call_valid_json(self):
        self.go()
        self.go()
        with open(self.ledger) as handle:
            lines = handle.read().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            json.loads(line)

    def test_day_total_accumulates(self):
        self.go()
        first = self.rows()[0]["est_cost_usd"]
        result = self.go()
        self.assertAlmostEqual(result["day_est_usd"], first * 2, places=6)

    def test_thinking_tokens_count_as_output(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": "x"}]}}],
                              "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20,
                                                "thoughtsTokenCount": 30}}
        result = self.go()
        self.assertEqual(result["tokens"], {"prompt": 100, "output": 50, "total": 150})


class EvidencedModelTests(Base):
    def test_unknown_when_no_model_version(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": "x"}]}}],
                              "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}}
        result = self.go()
        self.assertEqual(result["model_evidenced"], "UNKNOWN")
        self.assertEqual(self.rows()[0]["model_evidenced"], "UNKNOWN")
        self.assertEqual(result["model_requested"], "m-test")

    def test_evidenced_read_from_response_not_requested(self):
        self.fake.response = dict(self.fake.response, modelVersion="served-by-something-else")
        result = self.go()
        self.assertEqual(result["model_evidenced"], "served-by-something-else")
        self.assertNotEqual(result["model_evidenced"], result["model_requested"])

    def test_evidenced_model_price_used_when_in_table(self):
        self.fake.response = dict(self.fake.response, modelVersion="m-test-001")
        self.fake.response["usageMetadata"] = {"promptTokenCount": 1_000_000, "candidatesTokenCount": 0}
        result = self.go()
        self.assertAlmostEqual(result["est_cost_usd"], 2.0)  # m-test-001 input price, not m-test

    def test_missing_usage_is_estimated_not_zero(self):
        self.fake.response = {"candidates": [{"content": {"parts": [{"text": "abcdefgh"}]}}]}
        self.go()
        row = self.rows()[0]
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

    def test_shipped_price_table_loads_and_is_labelled(self):
        table = g.load_prices(g.PRICES_PATH)
        self.assertIn("gemini-2.5-pro", table)
        self.assertIn("gemini-2.5-flash", table)
        with open(g.PRICES_PATH) as handle:
            self.assertIn("PLACEHOLDER", json.load(handle)["_note"])

    def test_malformed_price_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            with open(path, "w") as handle:
                handle.write('{"models": {"m": {"input_per_1m_usd": "free"}}}')
            with self.assertRaises(g.BadInput):
                g.load_prices(path)


class ClassifyTests(unittest.TestCase):
    def test_table(self):
        cases = [
            ("Service Unavailable", 503, (5, "UPSTREAM_OUTAGE")),
            ("HTTP 500 internal", None, (5, "UPSTREAM_OUTAGE")),
            ("The request timed out", None, (5, "UPSTREAM_OUTAGE")),
            ("RESOURCE_EXHAUSTED rate limit", 429, (5, "UPSTREAM_RATE_LIMIT")),
            ("bare 429", None, (5, "UPSTREAM_RATE_LIMIT")),
            ("429 billing account balance is depleted", None, (4, "BALANCE_DEPLETED")),
            ("Your prepaid credits are depleted", 429, (4, "BALANCE_DEPLETED")),
            ("model not found", 404, (6, "BAD_INPUT")),
            ("API key not valid", 400, (6, "BAD_INPUT")),
            ("no candidates in response", None, (5, "EMPTY_RESPONSE")),
            ("something unrecognised", None, (5, "UPSTREAM_OUTAGE")),
        ]
        for message, status, want in cases:
            with self.subTest(message=message):
                self.assertEqual(g.classify_failure(message, status), want)

    def test_bare_429_is_not_a_balance_problem(self):
        self.assertNotEqual(g.classify_failure("429 Too Many Requests")[0], 4)


class UpstreamFailureTests(Base):
    def test_transport_error_maps_and_is_logged(self):
        self.fake.error = g.TransportError(503, "overloaded")
        with self.assertRaises(g.UpstreamError) as ctx:
            self.go()
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertEqual(self.rows()[0]["status"], "error:UPSTREAM_OUTAGE")
        self.assertEqual(self.rows()[0]["est_cost_usd"], 0.0)

    def test_balance_depleted_exit_4(self):
        self.fake.error = g.TransportError(429, "billing balance depleted")
        with self.assertRaises(g.UpstreamError) as ctx:
            self.go()
        self.assertEqual(ctx.exception.exit_code, 4)

    def test_empty_response_is_failure_but_logged_and_billed(self):
        self.fake.response = {"candidates": [], "usageMetadata": {"promptTokenCount": 10}}
        with self.assertRaises(g.UpstreamError) as ctx:
            self.go()
        self.assertEqual(ctx.exception.token, "EMPTY_RESPONSE")
        self.assertEqual(self.rows()[0]["prompt_tokens"], 10)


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

    def test_config_from_env_defaults_and_errors(self):
        cfg = g.Config.from_env({})
        self.assertEqual((cfg.daily_cap_usd, cfg.rollover_hour, cfg.ledger_path),
                         (1.0, 3, "./spend-ledger.jsonl"))
        self.assertEqual(cfg.api_key, "")
        for bad in ({"LLM_SPEND_DAILY_CAP_USD": "abc"}, {"LLM_SPEND_DAILY_CAP_USD": "-1"},
                    {"LLM_SPEND_DAY_ROLLOVER_HOUR": "24"}, {"LLM_SPEND_DAY_ROLLOVER_HOUR": "x"}):
            with self.subTest(bad=bad), self.assertRaises(g.BadInput):
                g.Config.from_env(bad)

    def test_key_read_from_gemini_api_key_only(self):
        cfg = g.Config.from_env({"GEMINI_API_KEY": " abc ", "GOOGLE_API_KEY": "other"})
        self.assertEqual(cfg.api_key, "abc")
        self.assertEqual(g.Config.from_env({"GOOGLE_API_KEY": "other"}).api_key, "")


class WireTests(Base):
    def test_payload_and_url(self):
        seen = {}

        def spy(url, payload, key, timeout):
            seen.update(url=url, payload=payload, key=key)
            return self.fake.response

        g.call("hello", model="m-test", system="be brief", config=self.cfg, transport=spy,
               clock=lambda: NOW)
        self.assertTrue(seen["url"].endswith("/m-test:generateContent"))
        self.assertNotIn(seen["key"], seen["url"])
        self.assertEqual(seen["payload"]["contents"][0]["parts"][0]["text"], "hello")
        self.assertEqual(seen["payload"]["systemInstruction"]["parts"][0]["text"], "be brief")

    def test_cli_success_prints_text_and_estimated_line(self):
        env = {"GEMINI_API_KEY": "x", "LLM_SPEND_LEDGER": self.ledger, "LLM_SPEND_PRICES": self.prices}
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = g.main(["-m", "m-test", "hi"], environ=env, transport=self.fake, clock=lambda: NOW)
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "ok")
        self.assertIn("ESTIMATED", err.getvalue())

    def test_status_command(self):
        self.plant(json.dumps({"epoch": NOW, "est_cost_usd": 0.25}))
        env = {"LLM_SPEND_LEDGER": self.ledger}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = g.main(["--status"], environ=env, clock=lambda: NOW)
        self.assertEqual(code, 0)
        self.assertIn("$0.2500", out.getvalue())
        self.assertIn("ESTIMATED", out.getvalue())


class SelftestTests(unittest.TestCase):
    def test_selftest_passes(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = g.selftest()
        self.assertEqual(code, 0)
        self.assertIn("7/7", out.getvalue())

    def test_mutant_really_lacks_the_cap_check(self):
        mutant = g._mutant_module()
        try:
            mutant.enforce_cap(99.0, 1.0)  # must NOT raise in the mutant
            with self.assertRaises(g.CapExceeded):
                g.enforce_cap(99.0, 1.0)
        finally:
            import sys
            sys.modules.pop("llm_spend_guard_mutant", None)


if __name__ == "__main__":
    unittest.main()
