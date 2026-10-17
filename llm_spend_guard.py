#!/usr/bin/env python3
"""llm_spend_guard: call Gemini generateContent with a daily spend cap that fails closed.

What it does, in order, on every call:
  1. Validates the input, the config and the API key (env var GEMINI_API_KEY only).
  2. Reads the whole ledger. A corrupt ledger line refuses the call: a ledger you cannot
     read must never be treated as "nothing spent".
  3. Sums the ESTIMATED spend since the last day rollover (default 03:00 local) and refuses
     the call if that sum is already at or over the cap. This happens BEFORE the transport
     is invoked, so a refused call costs nothing.
  4. Makes the call through an injectable transport (urllib by default).
  5. Appends one JSON line to the ledger: tokens, ESTIMATED cost, the model that was asked
     for and the model the response says answered (or the literal UNKNOWN).

Library use:
    from llm_spend_guard import call, Config
    result = call("Say hello", model="gemini-2.5-flash", config=Config.from_env())

CLI use:
    python3 llm_spend_guard.py "Say hello" --model gemini-2.5-flash
    python3 llm_spend_guard.py --status
    python3 llm_spend_guard.py --selftest

Exit codes: 0 ok, 3 refused by the guard (cap reached or ledger unusable), 4 prepaid balance
depleted, 5 upstream outage or rate limit (retryable), 6 bad input or config.

Every dollar figure here is an ESTIMATE from token counts and an editable price table.
It is not a receipt and it is not the provider's bill.

Python 3.9+, standard library only.
"""

import argparse
import contextlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import types
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_CAP_USD = 1.00
DEFAULT_LEDGER = "./spend-ledger.jsonl"
DEFAULT_ROLLOVER_HOUR = 3
DEFAULT_TIMEOUT_S = 180.0
COST_LABEL = "ESTIMATED from token counts and prices.json, not a receipt"
PRICES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prices.json")

EXIT_OK = 0
EXIT_REFUSED = 3
EXIT_BALANCE = 4
EXIT_OUTAGE = 5
EXIT_BAD_INPUT = 6

Transport = Callable[[str, Dict[str, Any], str, float], Dict[str, Any]]
Clock = Callable[[], float]


# --------------------------------------------------------------------------- errors

class GuardError(Exception):
    """Base class for every refusal or failure this module raises on purpose.

    Attributes: exit_code (process exit code) and token (short stable name for the cause).
    """

    exit_code = EXIT_BAD_INPUT
    token = "BAD_INPUT"


class CapExceeded(GuardError):
    """Estimated spend for the current budget day is at or over the cap."""

    exit_code = EXIT_REFUSED
    token = "BLOCKED_BY_CAP"


class LedgerCorrupt(GuardError):
    """The ledger has a line that cannot be read as a spend record, so spend is unknown."""

    exit_code = EXIT_REFUSED
    token = "LEDGER_CORRUPT"


class LedgerWriteError(GuardError):
    """The ledger cannot be appended to. Refused before the call when detectable."""

    exit_code = EXIT_REFUSED
    token = "LEDGER_WRITE_FAILED"


class BadInput(GuardError):
    """Caller error: empty prompt, unknown model, missing key, bad config value."""

    exit_code = EXIT_BAD_INPUT
    token = "BAD_INPUT"


class TransportError(Exception):
    """Raised by a transport for any failed request.

    Attributes: status (HTTP status or None for connection errors) and message (provider text).
    """

    def __init__(self, status: Optional[int], message: str) -> None:
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status
        self.message = message


class UpstreamError(GuardError):
    """The provider call failed. exit_code and token come from classify_failure()."""

    def __init__(self, message: str, exit_code: int, token: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.token = token


# --------------------------------------------------------------------------- config

@dataclass
class Config:
    """Settings for one process. Build with Config.from_env() or construct directly in tests."""

    api_key: str = ""
    daily_cap_usd: float = DEFAULT_CAP_USD
    ledger_path: str = DEFAULT_LEDGER
    rollover_hour: int = DEFAULT_ROLLOVER_HOUR
    prices_path: str = PRICES_PATH
    timeout_s: float = DEFAULT_TIMEOUT_S

    @classmethod
    def from_env(cls, environ: Optional[Dict[str, str]] = None) -> "Config":
        """Read settings from environment variables.

        Input: a mapping (defaults to os.environ). Output: a Config. Raises BadInput on a
        value that does not parse. The key is read from GEMINI_API_KEY and nowhere else.
        """
        env = os.environ if environ is None else environ
        try:
            cap = float(env.get("LLM_SPEND_DAILY_CAP_USD", DEFAULT_CAP_USD))
        except ValueError:
            raise BadInput("LLM_SPEND_DAILY_CAP_USD is not a number")
        if not math.isfinite(cap) or cap < 0:
            raise BadInput("LLM_SPEND_DAILY_CAP_USD must be a finite number >= 0")
        try:
            hour = int(env.get("LLM_SPEND_DAY_ROLLOVER_HOUR", DEFAULT_ROLLOVER_HOUR))
        except ValueError:
            raise BadInput("LLM_SPEND_DAY_ROLLOVER_HOUR is not an integer")
        if not 0 <= hour <= 23:
            raise BadInput("LLM_SPEND_DAY_ROLLOVER_HOUR must be 0 to 23")
        return cls(
            api_key=env.get("GEMINI_API_KEY", "").strip(),
            daily_cap_usd=cap,
            ledger_path=env.get("LLM_SPEND_LEDGER", DEFAULT_LEDGER),
            rollover_hour=hour,
            prices_path=env.get("LLM_SPEND_PRICES", PRICES_PATH),
        )


# --------------------------------------------------------------------------- failure classes

_BILLING_WORDS = ("balance", "billing", "credit", "depleted", "prepay", "prepaid",
                  "payment", "free tier", "reload")


def classify_failure(message: str, status: Optional[int] = None) -> Tuple[int, str]:
    """Map an upstream failure to an exit code and a short token.

    Input: the error text and, if known, the HTTP status. When status is None a three digit
    status is looked for inside the text. Output: (exit_code, token).

    Order matters. A depleted balance and a rate limit can both arrive as HTTP 429, and they
    are different conditions: a rate limit clears itself, a dead balance only clears when
    someone adds funds. So the balance class needs a billing word; a bare 429 never counts.
    """
    low = (message or "").lower()
    if status is None:
        found = re.search(r"\b([45]\d\d)\b", low)
        status = int(found.group(1)) if found else None
    if any(word in low for word in _BILLING_WORDS):
        return EXIT_BALANCE, "BALANCE_DEPLETED"
    if status == 429 or "rate limit" in low or "rate_limit" in low or "resource_exhausted" in low:
        return EXIT_OUTAGE, "UPSTREAM_RATE_LIMIT"
    if "empty response" in low or "no candidates" in low:
        return EXIT_OUTAGE, "EMPTY_RESPONSE"
    if status in (408, 425) or (status is not None and status >= 500):
        return EXIT_OUTAGE, "UPSTREAM_OUTAGE"
    if status is not None and 400 <= status < 500:
        return EXIT_BAD_INPUT, "BAD_INPUT"
    # Unknown failures are treated as retryable outages: nothing says the input was wrong.
    return EXIT_OUTAGE, "UPSTREAM_OUTAGE"


# --------------------------------------------------------------------------- day window

def day_start(now: float, rollover_hour: int) -> float:
    """Epoch seconds of the most recent local rollover boundary at or before now.

    Input: epoch seconds, hour 0-23 in local time. Output: epoch seconds.
    The previous boundary is built from the calendar (day minus one) rather than by
    subtracting 86400, so the boundary stays on the wall-clock hour across a DST change.
    """
    lt = time.localtime(now)
    boundary = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, rollover_hour, 0, 0, 0, 0, -1))
    if boundary <= now:
        return boundary
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday - 1, rollover_hour, 0, 0, 0, 0, -1))


# --------------------------------------------------------------------------- ledger

def _valid_number(value: Any) -> bool:
    """True for a finite, non-negative int or float that is not a bool."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def read_ledger(path: str) -> List[Dict[str, Any]]:
    """Read every ledger row, strictly.

    Input: ledger path. Output: list of row dicts. A missing file is an empty ledger (the
    file is created by the first call). Blank lines are skipped. Any other line that is not
    a JSON object with a numeric epoch and est_cost_usd raises LedgerCorrupt naming the
    line number. The whole file is checked, old lines included: spend is only known if the
    entire record is readable.
    """
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise LedgerCorrupt(f"ledger {path} cannot be read ({exc}); refusing, spend is unknown")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise LedgerCorrupt(f"ledger {path} line {number} is not valid JSON; "
                                "refusing, spend is unknown. Repair or move the file.")
        if not (isinstance(row, dict) and _valid_number(row.get("epoch"))
                and _valid_number(row.get("est_cost_usd"))):
            raise LedgerCorrupt(f"ledger {path} line {number} is not a spend record "
                                "(needs numeric epoch and est_cost_usd); refusing, "
                                "spend is unknown. Repair or move the file.")
        rows.append(row)
    return rows


def day_spend(path: str, now: float, rollover_hour: int) -> float:
    """ESTIMATED USD spent in the current budget day.

    Input: ledger path, epoch now, rollover hour. Output: sum of est_cost_usd for rows at or
    after the last rollover boundary. Rows stamped in the future (clock skew) are counted,
    which errs toward refusing. Raises LedgerCorrupt per read_ledger().
    """
    start = day_start(now, rollover_hour)
    return sum(row["est_cost_usd"] for row in read_ledger(path) if row["epoch"] >= start)


def append_row(path: str, row: Dict[str, Any]) -> None:
    """Append one JSON line to the ledger and flush it to disk.

    Input: ledger path, row dict. Output: none. Raises LedgerWriteError if the write fails.
    The line is written in a single write call.
    """
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise LedgerWriteError(f"cannot append to ledger {path}: {exc}")


def _check_ledger_writable(path: str) -> None:
    """Fail before spending if the ledger cannot be appended to. Creates parents and file."""
    try:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8"):
            pass
    except OSError as exc:
        raise LedgerWriteError(f"ledger {path} is not writable: {exc}; refusing before the call")


# --------------------------------------------------------------------------- prices

def load_prices(path: str) -> Dict[str, Dict[str, float]]:
    """Load the price table. Input: path to prices.json. Output: {model: {input, output}}.

    Each model maps to input_per_1m_usd and output_per_1m_usd. These are assumptions the
    user edits, not provider data. Raises BadInput if the file is missing or malformed.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        models = data["models"]
        table = {}
        for name, entry in models.items():
            inp, out = entry["input_per_1m_usd"], entry["output_per_1m_usd"]
            if not (_valid_number(inp) and _valid_number(out)):
                raise ValueError(f"bad price for {name}")
            table[name] = {"input": float(inp), "output": float(out)}
        return table
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise BadInput(f"price table {path} is missing or malformed ({exc})")


def estimate_cost(prices: Dict[str, Dict[str, float]], model: str,
                  prompt_tokens: int, output_tokens: int) -> float:
    """ESTIMATED USD for one call. Input: price table, model, token counts. Output: USD.

    Raises BadInput if the model has no price: a call that cannot be priced cannot be capped.
    """
    if model not in prices:
        raise BadInput(f"no price for model {model!r} in the price table; add it to prices.json")
    price = prices[model]
    return prompt_tokens / 1e6 * price["input"] + output_tokens / 1e6 * price["output"]


# --------------------------------------------------------------------------- transport

def urllib_transport(url: str, payload: Dict[str, Any], api_key: str,
                     timeout: float) -> Dict[str, Any]:
    """Default transport: POST JSON with urllib. Output: parsed JSON response.

    The key goes in the x-goog-api-key header, not the URL, so it stays out of logs and
    error text. Raises TransportError on an HTTP error, a connection error or a timeout.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise TransportError(exc.code, detail)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise TransportError(None, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- the guard

def enforce_cap(spent_usd: float, cap_usd: float) -> None:
    """Refuse when estimated spend has reached the cap. Raises CapExceeded; returns None.

    This is the one comparison the selftest mutates to prove its control can fail.
    """
    if spent_usd >= cap_usd:  # cap-check
        raise CapExceeded(
            f"estimated spend ${spent_usd:.4f} for this budget day is at or over the "
            f"${cap_usd:.2f} cap. Refusing before the call. (Figures are ESTIMATED.)")


def _extract(response: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Pull reply text and usage metadata out of a generateContent response."""
    text = "".join(
        part.get("text", "")
        for cand in response.get("candidates", []) or []
        for part in (cand.get("content", {}) or {}).get("parts", []) or []
    )
    usage = response.get("usageMetadata") or {}
    return text, usage


def call(prompt: str, *, model: str = DEFAULT_MODEL, label: str = "unlabeled",
         system: str = "", config: Optional[Config] = None,
         transport: Optional[Transport] = None, clock: Optional[Clock] = None) -> Dict[str, Any]:
    """Guarded generateContent call.

    Input: prompt text; model name; a label stored in the ledger; optional system text;
    a Config (default Config.from_env()); a transport(url, payload, api_key, timeout) callable
    (default urllib); a clock returning epoch seconds (default time.time).
    Output: dict with text, model_requested, model_evidenced, tokens, est_cost_usd,
    day_est_usd and cost_note. Raises a GuardError subclass on refusal or failure.

    A refused call (cap, corrupt ledger, bad input) never reaches the transport and writes no
    ledger row. A failed upstream call writes a row with zero tokens and the failure status,
    because a timeout may still have been billed and the ledger records that a call was made.
    """
    cfg = config if config is not None else Config.from_env()
    send = transport if transport is not None else urllib_transport
    now_fn = clock if clock is not None else time.time

    if not isinstance(prompt, str) or not prompt.strip():
        raise BadInput("prompt is empty")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model or ""):
        raise BadInput(f"model name {model!r} is not a plain model id")
    if not cfg.api_key:
        raise BadInput("GEMINI_API_KEY is not set")
    prices = load_prices(cfg.prices_path)
    estimate_cost(prices, model, 0, 0)  # unknown model fails here, before any spend

    now = now_fn()  # the one clock read for this call; the ledger stamp comes from it
    _check_ledger_writable(cfg.ledger_path)
    spent = day_spend(cfg.ledger_path, now, cfg.rollover_hour)  # raises LedgerCorrupt
    enforce_cap(spent, cfg.daily_cap_usd)

    payload: Dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    url = f"{API_BASE}/{model}:generateContent"

    row: Dict[str, Any] = {
        "epoch": now,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
        "label": label,
        "model_requested": model,
        "model_evidenced": "UNKNOWN",
        "prompt_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "est_cost_usd": 0.0,
        "day_est_usd": round(spent, 6),
        "cost_note": COST_LABEL,
        "status": "ok",
    }
    try:
        response = send(url, payload, cfg.api_key, cfg.timeout_s)
    except TransportError as exc:
        code, token = classify_failure(exc.message, exc.status)
        row["status"] = f"error:{token}"
        append_row(cfg.ledger_path, row)
        raise UpstreamError(str(exc), code, token)

    text, usage = _extract(response)
    evidenced = response.get("modelVersion")
    row["model_evidenced"] = evidenced if isinstance(evidenced, str) and evidenced else "UNKNOWN"
    if usage and "promptTokenCount" in usage:
        ptok = int(usage.get("promptTokenCount", 0))
        otok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        row["token_source"] = "usage_metadata"
    else:
        # No usage block: do not record zero spend. Estimate from text length, 4 chars/token.
        ptok = math.ceil(len(prompt) / 4)
        otok = math.ceil(len(text) / 4)
        row["token_source"] = "char_estimate"
    price_key = row["model_evidenced"] if row["model_evidenced"] in prices else model
    est = estimate_cost(prices, price_key, ptok, otok)
    row.update(prompt_tokens=ptok, output_tokens=otok, total_tokens=ptok + otok,
               est_cost_usd=round(est, 6), day_est_usd=round(spent + est, 6))
    if not text.strip():
        row["status"] = "error:EMPTY_RESPONSE"
    append_row(cfg.ledger_path, row)
    if not text.strip():
        raise UpstreamError("empty response: no candidates or no text (the call is in the "
                            "ledger because it may have been billed)", EXIT_OUTAGE, "EMPTY_RESPONSE")
    return {
        "text": text,
        "model_requested": model,
        "model_evidenced": row["model_evidenced"],
        "tokens": {"prompt": ptok, "output": otok, "total": ptok + otok},
        "est_cost_usd": row["est_cost_usd"],
        "day_est_usd": row["day_est_usd"],
        "cost_note": COST_LABEL,
    }


# --------------------------------------------------------------------------- CLI

def main(argv: Optional[List[str]] = None, environ: Optional[Dict[str, str]] = None,
         transport: Optional[Transport] = None, clock: Optional[Clock] = None) -> int:
    """CLI entry. Input: argv, optional environ/transport/clock for tests. Output: exit code."""
    parser = argparse.ArgumentParser(description="Gemini caller with a fail-closed daily spend cap")
    parser.add_argument("prompt", nargs="?", help="prompt text; read from stdin if omitted")
    parser.add_argument("--model", "-m", default=DEFAULT_MODEL)
    parser.add_argument("--system", "-s", default="")
    parser.add_argument("--label", default="cli")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--status", action="store_true", help="print today's estimated spend")
    parser.add_argument("--selftest", action="store_true", help="run the negative controls")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()
    try:
        cfg = Config.from_env(environ)
        if args.status:
            now = (clock or time.time)()
            spent = day_spend(cfg.ledger_path, now, cfg.rollover_hour)
            start = time.strftime("%Y-%m-%d %H:%M", time.localtime(day_start(now, cfg.rollover_hour)))
            print(f"ESTIMATED spend since {start}: ${spent:.4f} of ${cfg.daily_cap_usd:.2f} cap")
            return EXIT_OK
        prompt = args.prompt if args.prompt is not None else sys.stdin.read()
        result = call(prompt, model=args.model, label=args.label, system=args.system,
                      config=cfg, transport=transport, clock=clock)
    except GuardError as exc:
        print(f"llm-spend-guard: {exc.token}: {exc}", file=sys.stderr)
        return exc.exit_code
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print(result["text"])
    print(f"[llm-spend-guard] requested={result['model_requested']} "
          f"evidenced={result['model_evidenced']} tokens={result['tokens']['total']} "
          f"est_cost=${result['est_cost_usd']:.6f} (ESTIMATED) "
          f"day_total=${result['day_est_usd']:.4f} (ESTIMATED)", file=sys.stderr)
    return EXIT_OK


# --------------------------------------------------------------------------- selftest

class _FakeTransport:
    """Counts calls and returns a canned response. Used only by tests and the selftest."""

    def __init__(self, response: Optional[Dict[str, Any]] = None,
                 error: Optional[TransportError] = None) -> None:
        self.calls = 0
        self.response = response if response is not None else {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            "modelVersion": "fake-model-version",
        }
        self.error = error

    def __call__(self, url: str, payload: Dict[str, Any], api_key: str,
                 timeout: float) -> Dict[str, Any]:
        self.calls += 1
        if self.error:
            raise self.error
        return self.response


def _write_prices(directory: str) -> str:
    """Write a small price table into directory. Output: its path."""
    path = os.path.join(directory, "prices.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"models": {DEFAULT_MODEL: {"input_per_1m_usd": 1.0, "output_per_1m_usd": 10.0}}},
                  handle)
    return path


def _probe(module: Any, ledger_rows: List[str]) -> Dict[str, Any]:
    """Drive module.main() end to end against a planted ledger.

    Input: a module exposing main() (the real one or a mutant) and raw ledger lines.
    Output: {"exit": process exit code, "transport_calls": int}. Everything real runs except
    the transport, which is a counting fake, so no HTTP request is made.
    """
    with tempfile.TemporaryDirectory() as tmp:
        ledger = os.path.join(tmp, "ledger.jsonl")
        with open(ledger, "w", encoding="utf-8") as handle:
            handle.write("".join(line + "\n" for line in ledger_rows))
        env = {"GEMINI_API_KEY": "selftest-placeholder", "LLM_SPEND_LEDGER": ledger,
               "LLM_SPEND_DAILY_CAP_USD": "1.00", "LLM_SPEND_PRICES": _write_prices(tmp)}
        fake = _FakeTransport()
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            code = module.main(["probe prompt"], environ=env, transport=fake,
                               clock=lambda: _SELFTEST_NOW)
    return {"exit": code, "transport_calls": fake.calls}


_SELFTEST_NOW = time.mktime((2026, 3, 10, 12, 0, 0, 0, 0, -1))


def _row_json(cost: float, epoch: Optional[float] = None) -> str:
    """One valid ledger line with the given cost, stamped at the selftest clock by default."""
    return json.dumps({"epoch": _SELFTEST_NOW if epoch is None else epoch, "est_cost_usd": cost})


def _mutant_module() -> types.ModuleType:
    """Build a copy of this module with the cap comparison disabled.

    Output: the mutant module. The replacement must match exactly once, otherwise the control
    would be testing nothing and this raises RuntimeError.
    """
    with open(os.path.abspath(__file__), "r", encoding="utf-8") as handle:
        source = handle.read()
    needle = "if spent_usd >= cap_usd:" + "  # cap-check"
    if source.count(needle) != 1:
        raise RuntimeError("mutation target not found exactly once; control cannot run")
    mutant = types.ModuleType("llm_spend_guard_mutant")
    mutant.__file__ = os.path.abspath(__file__)
    sys.modules["llm_spend_guard_mutant"] = mutant
    try:
        exec(compile(source.replace(needle, "if False:" + "  # cap-check"), "<mutant>", "exec"),
             mutant.__dict__)
    except BaseException:
        sys.modules.pop("llm_spend_guard_mutant", None)
        raise
    return mutant


def selftest() -> int:
    """Run the negative controls. Output: 0 if every control ran and did its job, else 1.

    Each control plants a failure and asserts the mechanism catches it. The last one proves
    the over-cap control can fail: it removes the cap check from a copy of the guard and
    requires the same planted row to now slip through to the transport.
    """
    results: Dict[str, Tuple[bool, str]] = {}

    def control(name: str, fn: Callable[[], Tuple[bool, str]]) -> None:
        try:
            results[name] = fn()
        except Exception as exc:  # a control that crashes did not do its job
            results[name] = (False, f"crashed: {type(exc).__name__}: {exc}")

    def over_cap() -> Tuple[bool, str]:
        got = _probe(sys.modules[__name__], [_row_json(99.0)])
        ok = got["exit"] == EXIT_REFUSED and got["transport_calls"] == 0
        return ok, f"exit={got['exit']} (want 3), transport calls={got['transport_calls']} (want 0)"

    def under_cap_control() -> Tuple[bool, str]:
        got = _probe(sys.modules[__name__], [_row_json(0.01)])
        ok = got["exit"] == EXIT_OK and got["transport_calls"] == 1
        return ok, f"exit={got['exit']} (want 0), transport calls={got['transport_calls']} (want 1)"

    def corrupt_line() -> Tuple[bool, str]:
        got = _probe(sys.modules[__name__], [_row_json(0.01), "{this is not json"])
        ok = got["exit"] == EXIT_REFUSED and got["transport_calls"] == 0
        return ok, f"exit={got['exit']} (want 3), transport calls={got['transport_calls']} (want 0)"

    def wrong_shape_line() -> Tuple[bool, str]:
        got = _probe(sys.modules[__name__], [json.dumps({"epoch": "yesterday", "est_cost_usd": 0.01})])
        ok = got["exit"] == EXIT_REFUSED and got["transport_calls"] == 0
        return ok, f"exit={got['exit']} (want 3), transport calls={got['transport_calls']} (want 0)"

    def classification() -> Tuple[bool, str]:
        cases = [
            ("HTTP 503 Service Unavailable, model overloaded", None, (EXIT_OUTAGE, "UPSTREAM_OUTAGE")),
            ("read timed out", None, (EXIT_OUTAGE, "UPSTREAM_OUTAGE")),
            ("429 RESOURCE_EXHAUSTED rate limit exceeded", None, (EXIT_OUTAGE, "UPSTREAM_RATE_LIMIT")),
            ("429 RESOURCE_EXHAUSTED billing account balance is depleted", None,
             (EXIT_BALANCE, "BALANCE_DEPLETED")),
            ("model not found", 404, (EXIT_BAD_INPUT, "BAD_INPUT")),
            ("API key not valid", 400, (EXIT_BAD_INPUT, "BAD_INPUT")),
            ("some entirely novel transport error", None, (EXIT_OUTAGE, "UPSTREAM_OUTAGE")),
        ]
        bad = [(msg, classify_failure(msg, st), want) for msg, st, want in cases
               if classify_failure(msg, st) != want]
        return not bad, f"{len(cases) - len(bad)}/{len(cases)} planted failures mapped correctly" + (
            f"; wrong: {bad[0]}" if bad else "")

    def rollover() -> Tuple[bool, str]:
        def at(day: int, hour: int, minute: int = 0, second: int = 0) -> float:
            return time.mktime((2026, 3, day, hour, minute, second, 0, 0, -1))
        boundary = at(10, 3)
        checks = [
            day_start(boundary - 1, 3) == at(9, 3),
            day_start(boundary, 3) == boundary,
            day_start(at(10, 23), 3) == boundary,
        ]
        return all(checks), f"boundary checks passed: {sum(checks)}/3"

    def mutation() -> Tuple[bool, str]:
        real = _probe(sys.modules[__name__], [_row_json(99.0)])
        mutant = _mutant_module()
        try:
            broken = _probe(mutant, [_row_json(99.0)])
        finally:
            sys.modules.pop("llm_spend_guard_mutant", None)
        real_ok = real["exit"] == EXIT_REFUSED and real["transport_calls"] == 0
        # The mutant must fail THROUGH the cap check: the call goes out instead of being refused.
        mutant_fails = broken["exit"] == EXIT_OK and broken["transport_calls"] == 1
        return real_ok and mutant_fails, (
            f"real guard: exit={real['exit']} calls={real['transport_calls']}; "
            f"cap check removed: exit={broken['exit']} calls={broken['transport_calls']} "
            "(want the planted row to slip through)")

    control("1 over-cap row refused before transport", over_cap)
    control("1b under-cap ledger is allowed through (findability)", under_cap_control)
    control("2 corrupt ledger line refused", corrupt_line)
    control("2b non-record ledger line refused", wrong_shape_line)
    control("3 upstream failures map to exit codes", classification)
    control("4 mutation: control fails when cap check is removed", mutation)
    control("5 day rollover boundary", rollover)

    expected = 7
    failed = [name for name, (ok, _) in results.items() if not ok]
    for name, (ok, detail) in results.items():
        print(f"[{'ok' if ok else 'FAIL'}] control {name}: {detail}")
    if len(results) != expected or failed:
        print(f"SELFTEST FAIL: {len(results)}/{expected} controls ran, {len(failed)} failed",
              file=sys.stderr)
        return 1
    print(f"SELFTEST PASS: {expected}/{expected} controls ran and each did its job")
    return 0


if __name__ == "__main__":
    sys.exit(main())
