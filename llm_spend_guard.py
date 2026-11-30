#!/usr/bin/env python3
"""llm_spend_guard: call Gemini generateContent with a daily spend cap that fails closed.

What it does, in order, on every call:
  1. Validates the input, the config and the API key (env var GEMINI_API_KEY only).
  2. Computes a reserved estimate for the call: input tokens bounded by the prompt's UTF-8
     byte count, plus a configurable number of output tokens, priced from prices.json.
  3. Under an exclusive file lock on the ledger: reads the whole ledger (a corrupt line
     refuses the call), sums the ESTIMATED spend since the last day rollover (default 03:00
     local), refuses if that sum plus the reserved estimate would exceed the cap, and
     otherwise appends a "pending" row carrying the reserved estimate. The lock is released
     before the API call. If the pending row cannot be written, nothing is sent.
  4. Makes the call through an injectable transport (urllib by default).
  5. In a finally block, appends a final row with the same call_id. The final row replaces
     the pending row in every spend total. If the process dies before this step, the
     pending row stays and is counted at its reserved estimate.

Library use:
    from llm_spend_guard import call, Config
    result = call("Say hello", model="gemini-2.5-flash", config=Config.from_env())

CLI use:
    python3 llm_spend_guard.py "Say hello" --model gemini-2.5-flash
    python3 llm_spend_guard.py --status
    python3 llm_spend_guard.py --selftest

Exit codes: 0 ok, 1 selftest failed or unexpected internal error, 2 command line usage
error, 3 refused by the guard (cap reached or ledger unusable), 4 prepaid balance depleted,
5 upstream outage, rate limit or unusable response (retryable), 6 bad input or config.

Every dollar figure here is an ESTIMATE from token counts and an editable price table.
It is not a receipt and it is not the provider's bill.

Python 3.9+, standard library only. Ledger locking uses fcntl and is POSIX-only.
"""

import argparse
import contextlib
import errno
import importlib.util
import io
import json
import math
import os
import re
import sys
import sysconfig
import tempfile
import time
import uuid
import urllib.error
import urllib.request
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

try:
    import fcntl
except ImportError:  # Windows and other non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_CAP_USD = 1.00
DEFAULT_LEDGER = "./spend-ledger.jsonl"
DEFAULT_ROLLOVER_HOUR = 3
DEFAULT_TIMEOUT_S = 180.0
DEFAULT_RESERVE_OUTPUT_TOKENS = 8192
MAX_TOKENS_PER_CALL = 10 ** 9  # a usage count above this is treated as invalid, not priced
COST_LABEL = "ESTIMATED from token counts and prices.json, not a receipt"
def _default_prices_path() -> str:
    """Find prices.json. Output: beside this file in a clone, else the install's share folder."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prices.json")
    if os.path.exists(here):
        return here
    return os.path.join(sysconfig.get_path("data"), "share", "llm-spend-guard", "prices.json")


PRICES_PATH = _default_prices_path()

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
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
    """Estimated spend plus this call's reserved estimate would exceed the cap."""

    exit_code = EXIT_REFUSED
    token = "BLOCKED_BY_CAP"


class LedgerCorrupt(GuardError):
    """The ledger has a line that cannot be read as a spend record, so spend is unknown."""

    exit_code = EXIT_REFUSED
    token = "LEDGER_CORRUPT"


class LedgerWriteError(GuardError):
    """The ledger cannot be appended to. Raised before the call when the pending row fails."""

    exit_code = EXIT_REFUSED
    token = "LEDGER_WRITE_FAILED"


class BadInput(GuardError):
    """Caller error: empty prompt, unknown model, missing key, bad config value."""

    exit_code = EXIT_BAD_INPUT
    token = "BAD_INPUT"


class TransportError(Exception):
    """Raised by a transport for any failed request.

    Attributes: status (HTTP status, or None when no HTTP status was received) and message.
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
    """Settings for one process. Build with Config.from_env() or construct directly in tests.

    api_key is excluded from repr so a logged Config does not print the key.
    """

    api_key: str = field(default="", repr=False)
    daily_cap_usd: float = DEFAULT_CAP_USD
    ledger_path: str = DEFAULT_LEDGER
    rollover_hour: int = DEFAULT_ROLLOVER_HOUR
    prices_path: str = PRICES_PATH
    timeout_s: float = DEFAULT_TIMEOUT_S
    reserve_output_tokens: int = DEFAULT_RESERVE_OUTPUT_TOKENS

    @classmethod
    def from_env(cls, environ: Optional[Dict[str, str]] = None) -> "Config":
        """Read settings from environment variables.

        Input: a mapping (defaults to os.environ). Output: a validated Config. Raises BadInput
        on a value that does not parse. The key is read from GEMINI_API_KEY and nowhere else.
        """
        env = os.environ if environ is None else environ
        try:
            cap = float(env.get("LLM_SPEND_DAILY_CAP_USD", DEFAULT_CAP_USD))
        except (ValueError, OverflowError):
            raise BadInput("LLM_SPEND_DAILY_CAP_USD is not a number")
        try:
            hour = int(env.get("LLM_SPEND_DAY_ROLLOVER_HOUR", DEFAULT_ROLLOVER_HOUR))
        except ValueError:
            raise BadInput("LLM_SPEND_DAY_ROLLOVER_HOUR is not an integer")
        try:
            reserve = int(env.get("LLM_SPEND_RESERVE_OUTPUT_TOKENS", DEFAULT_RESERVE_OUTPUT_TOKENS))
        except ValueError:
            raise BadInput("LLM_SPEND_RESERVE_OUTPUT_TOKENS is not an integer")
        cfg = cls(
            api_key=env.get("GEMINI_API_KEY", "").strip(),
            daily_cap_usd=cap,
            ledger_path=env.get("LLM_SPEND_LEDGER", DEFAULT_LEDGER),
            rollover_hour=hour,
            prices_path=env.get("LLM_SPEND_PRICES", PRICES_PATH),
            reserve_output_tokens=reserve,
        )
        validate_config(cfg)
        return cfg


def validate_config(cfg: Config) -> None:
    """Reject a Config that would make the cap meaningless. Input: Config. Output: None.

    Raises BadInput. Runs in from_env() and again in call(), so a Config built directly in
    code gets the same checks as one read from the environment.
    """
    cap = cfg.daily_cap_usd
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not _finite(cap) or cap < 0:
        raise BadInput("daily cap must be a finite number >= 0 (LLM_SPEND_DAILY_CAP_USD)")
    hour = cfg.rollover_hour
    if isinstance(hour, bool) or not isinstance(hour, int) or not 0 <= hour <= 23:
        raise BadInput("rollover hour must be an integer 0 to 23 (LLM_SPEND_DAY_ROLLOVER_HOUR)")
    if not _valid_token_count(cfg.reserve_output_tokens):
        raise BadInput("reserve output tokens must be an integer from 0 to "
                       f"{MAX_TOKENS_PER_CALL} (LLM_SPEND_RESERVE_OUTPUT_TOKENS)")
    timeout = cfg.timeout_s
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or not _finite(timeout) or timeout <= 0:
        raise BadInput("timeout must be a finite number > 0")


# --------------------------------------------------------------------------- failure classes

# Explicit prepaid-balance wording. A bare "billing" is not here on purpose: Gemini's
# ordinary 429 quota message says "check your plan and billing details".
_BALANCE_PATTERNS = (
    r"\bprepay(?:ment)?\b",
    r"\bprepaid\b",
    r"\bcredits? (?:are |is |have been |has been )?depleted\b",
    r"\bbalance\b",
)


def classify_failure(message: str, status: Optional[int] = None) -> Tuple[int, str]:
    """Map an upstream failure to an exit code and a short token.

    Input: the error text and, if known, the HTTP status. When status is None, a status is
    read only from a leading code ("429 ...") or an explicit "HTTP 503" / "status 503" in
    the text, so byte counts and other numbers in an error message are not mistaken for one.
    Output: (exit_code, token).

    Order matters. HTTP 402 or explicit prepaid-balance wording maps to exit 4, which only
    clears when someone adds funds. HTTP 429 and RESOURCE_EXHAUSTED otherwise map to a
    retryable rate limit (exit 5).
    """
    low = (message or "").lower()
    if status is None:
        found = (re.match(r"\s*([45]\d\d)\b", low)
                 or re.search(r"\b(?:http|status|code)[\s:=]*([45]\d\d)\b", low))
        status = int(found.group(1)) if found else None
    if status == 402 or any(re.search(pattern, low) for pattern in _BALANCE_PATTERNS):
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


# --------------------------------------------------------------------------- numbers

def _finite(value: Any) -> bool:
    """math.isfinite that returns False instead of raising OverflowError on a huge int."""
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _valid_number(value: Any) -> bool:
    """True for a finite, non-negative int or float that is not a bool."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and _finite(value) and value >= 0)


def _valid_token_count(value: Any) -> bool:
    """True for an int (not a bool) from 0 to MAX_TOKENS_PER_CALL inclusive."""
    return (isinstance(value, int) and not isinstance(value, bool)
            and 0 <= value <= MAX_TOKENS_PER_CALL)


# --------------------------------------------------------------------------- ledger

_LOCK_WARNED = False


def _lock(fd: int, exclusive: bool) -> None:
    """Take a blocking flock on fd. On platforms without fcntl, warn once and continue."""
    global _LOCK_WARNED
    if fcntl is None:
        if not _LOCK_WARNED:
            warnings.warn("llm-spend-guard: file locking is unavailable on this platform "
                          "(no fcntl). Concurrent processes sharing one ledger can exceed "
                          "the cap.", RuntimeWarning, stacklevel=3)
            _LOCK_WARNED = True
        return
    fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)


@contextlib.contextmanager
def _ledger_fd(path: str, exclusive: bool) -> Iterator[Optional[int]]:
    """Open the ledger and hold a lock on it for the block.

    Input: path; exclusive=True opens for append (creating the file and its parent
    directories) under LOCK_EX, False opens read-only under LOCK_SH. Output: yields the
    file descriptor, or None when reading a ledger that does not exist yet. Closing the
    descriptor releases the lock. Open errors raise LedgerWriteError (exclusive) or
    LedgerCorrupt (read).
    """
    try:
        if exclusive:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        else:
            if not os.path.exists(path):
                yield None
                return
            fd = os.open(path, os.O_RDONLY)
    except OSError as exc:
        if exclusive:
            raise LedgerWriteError(f"ledger {path} cannot be opened for append: {exc}; "
                                   "refusing before the call")
        raise LedgerCorrupt(f"ledger {path} cannot be read ({exc}); refusing, spend is unknown")
    try:
        _lock(fd, exclusive)
        yield fd
    finally:
        os.close(fd)


def _read_all(fd: int) -> bytes:
    """Read the whole file behind fd from offset 0. Output: bytes."""
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while True:
        chunk = os.read(fd, 1 << 16)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _write_all(fd: int, data: bytes) -> None:
    """Write every byte of data to fd. Raises OSError (for example ENOSPC on a full disk)."""
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _append_line(fd: int, path: str, row: Dict[str, Any]) -> None:
    """Append one JSON line to the locked ledger fd and fsync it.

    Input: fd opened with O_APPEND and held under LOCK_EX, path (for messages), row dict.
    Output: None. On failure the file is truncated back to its previous size, so a partial
    line is not left behind, and LedgerWriteError is raised.
    """
    try:
        data = (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LedgerWriteError(f"ledger row for {path} cannot be serialised: {exc}")
    try:
        size = os.fstat(fd).st_size
    except OSError as exc:
        raise LedgerWriteError(f"cannot append to ledger {path}: {exc}")
    try:
        _write_all(fd, data)
        os.fsync(fd)
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.ftruncate(fd, size)
        raise LedgerWriteError(f"cannot append to ledger {path}: {exc}")


def _parse_ledger(data: bytes, path: str) -> List[Dict[str, Any]]:
    """Parse ledger bytes strictly. Output: list of row dicts. Raises LedgerCorrupt.

    Blank lines are skipped. Any other line must be a JSON object with a finite,
    non-negative numeric epoch and est_cost_usd; call_id, if present, must be a non-empty
    string; status, if present, must be a string.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LedgerCorrupt(f"ledger {path} is not UTF-8 ({exc}); refusing, spend is unknown")
    rows: List[Dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            raise LedgerCorrupt(f"ledger {path} line {number} is not valid JSON; "
                                "refusing, spend is unknown. Repair or move the file.")
        ok = (isinstance(row, dict) and _valid_number(row.get("epoch"))
              and _valid_number(row.get("est_cost_usd")))
        if ok and "call_id" in row:
            ok = isinstance(row["call_id"], str) and bool(row["call_id"])
        if ok and "status" in row:
            ok = isinstance(row["status"], str)
        if not ok:
            raise LedgerCorrupt(f"ledger {path} line {number} is not a spend record "
                                "(needs numeric epoch and est_cost_usd >= 0); refusing, "
                                "spend is unknown. Repair or move the file.")
        rows.append(row)
    return rows


def read_ledger(path: str) -> List[Dict[str, Any]]:
    """Read every ledger row, strictly, under a shared lock.

    Input: ledger path. Output: list of row dicts. A missing file is an empty ledger.
    The whole file is checked, old lines included: spend is only known if the entire
    record is readable. Raises LedgerCorrupt.
    """
    with _ledger_fd(path, exclusive=False) as fd:
        if fd is None:
            return []
        try:
            data = _read_all(fd)
        except OSError as exc:
            raise LedgerCorrupt(f"ledger {path} cannot be read ({exc}); refusing, spend is unknown")
    return _parse_ledger(data, path)


def effective_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse pending and final rows into one row per call.

    Input: parsed ledger rows. Output: the rows that count toward spend. A row without a
    call_id stands alone. For each call_id, the last row whose status is not "pending" is
    the call's record; if there is none (the process stopped before finalising), the
    pending row with the highest estimate is. So a finalised call is counted once, and an
    unfinalised call is still counted.
    """
    out: List[Dict[str, Any]] = []
    groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for row in rows:
        call_id = row.get("call_id")
        if call_id is None:
            out.append(row)
            continue
        group = groups.setdefault(call_id, {"pending": [], "final": []})
        group["pending" if row.get("status") == "pending" else "final"].append(row)
    for group in groups.values():
        if group["final"]:
            out.append(group["final"][-1])
        else:
            out.append(max(group["pending"], key=lambda r: r["est_cost_usd"]))
    return out


def spend_since(rows: List[Dict[str, Any]], start: float) -> float:
    """Sum est_cost_usd of the effective rows stamped at or after start. Output: USD.

    Rows stamped in the future (clock skew) are counted, which errs toward refusing.
    Every status counts: a billed error row costs money like an ok row.
    """
    return sum(row["est_cost_usd"] for row in effective_rows(rows) if row["epoch"] >= start)


def day_spend(path: str, now: float, rollover_hour: int) -> float:
    """ESTIMATED USD spent in the current budget day, including unfinalised calls.

    Input: ledger path, epoch now, rollover hour. Output: USD. Raises LedgerCorrupt.
    """
    return spend_since(read_ledger(path), day_start(now, rollover_hour))


def enforce_cap(spent_usd: float, reserve_usd: float, cap_usd: float) -> None:
    """Refuse when spend so far plus this call's reserved estimate would exceed the cap.

    Input: USD already counted today, USD reserved for this call, the cap. Output: None.
    Raises CapExceeded. This is the one comparison the selftest's mutation control
    replaces, in a separate copy of the module, to prove that control can fail.
    """
    if spent_usd + reserve_usd > cap_usd:
        raise CapExceeded(
            f"estimated spend {format_usd(spent_usd)} for this budget day plus this call's "
            f"reserved estimate {format_usd(reserve_usd)} would exceed the "
            f"{format_usd(cap_usd)} cap. Refusing before the call. (Figures are ESTIMATED.)")


def _reserve(cfg: Config, pending: Dict[str, Any], reserve_usd: float, now: float) -> float:
    """Check the cap and write the pending row in one locked step.

    Input: config, the pending row (mutated: day_est_usd is set), reserved USD, epoch now.
    Output: USD counted today before this call. Raises LedgerCorrupt, CapExceeded or
    LedgerWriteError; in each case nothing has been sent.
    """
    with _ledger_fd(cfg.ledger_path, exclusive=True) as fd:
        assert fd is not None
        try:
            data = _read_all(fd)
        except OSError as exc:
            raise LedgerCorrupt(f"ledger {cfg.ledger_path} cannot be read ({exc}); "
                                "refusing, spend is unknown")
        spent = spend_since(_parse_ledger(data, cfg.ledger_path),
                            day_start(now, cfg.rollover_hour))
        enforce_cap(spent, reserve_usd, cfg.daily_cap_usd)
        pending["day_est_usd"] = spent + reserve_usd
        _append_line(fd, cfg.ledger_path, pending)
    return spent


def _finalize(cfg: Config, row: Dict[str, Any]) -> None:
    """Append the final row for a call under the exclusive lock. Raises LedgerWriteError."""
    with _ledger_fd(cfg.ledger_path, exclusive=True) as fd:
        assert fd is not None
        _append_line(fd, cfg.ledger_path, row)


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
    except (OSError, ValueError, KeyError, TypeError, AttributeError,
            OverflowError, RecursionError) as exc:
        raise BadInput(f"price table {path} is missing or malformed ({exc})")


def estimate_cost(prices: Dict[str, Dict[str, float]], model: str,
                  prompt_tokens: int, output_tokens: int) -> float:
    """ESTIMATED USD for one call. Input: price table, model, token counts. Output: USD.

    Raises BadInput if the model has no price (a call that cannot be priced cannot be
    capped) or a token count is not a valid count. A product too large for a float is
    returned as the largest finite float, which refuses every later call that day.
    """
    if model not in prices:
        raise BadInput(f"no price for model {model!r} in the price table; add it to prices.json")
    if not (_valid_token_count(prompt_tokens) and _valid_token_count(output_tokens)):
        raise BadInput("token counts must be integers from 0 to "
                       f"{MAX_TOKENS_PER_CALL}")
    price = prices[model]
    cost = prompt_tokens / 1e6 * price["input"] + output_tokens / 1e6 * price["output"]
    return cost if _finite(cost) else sys.float_info.max


def price_call(prices: Dict[str, Dict[str, float]], requested: str, reported: str,
               prompt_tokens: int, output_tokens: int) -> Tuple[float, str]:
    """Price a call at the higher of the requested model's and the reported model's prices.

    Input: price table, requested model, model named by the response (or UNKNOWN), token
    counts. Output: (USD, model whose price was used). The response cannot lower its own
    price by naming a cheaper model.
    """
    cost, used = estimate_cost(prices, requested, prompt_tokens, output_tokens), requested
    if reported != requested and reported in prices:
        alt = estimate_cost(prices, reported, prompt_tokens, output_tokens)
        if alt > cost:
            cost, used = alt, reported
    return cost, used


# --------------------------------------------------------------------------- transport

def urllib_transport(url: str, payload: Dict[str, Any], api_key: str,
                     timeout: float) -> Dict[str, Any]:
    """Default transport: POST JSON with urllib. Output: parsed JSON response.

    The key goes in the x-goog-api-key header, not the URL, so it stays out of logs and
    error text. Raises TransportError for every failure: an HTTP error status (status set),
    and anything else, including connection errors, timeouts, a truncated body
    (http.client.IncompleteRead) and a body that is not JSON (status None).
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
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception as read_exc:
            detail = f"(error body unreadable: {type(read_exc).__name__})"
        raise TransportError(exc.code, detail or str(exc.reason))
    except Exception as exc:
        raise TransportError(None, f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- the guard

def _extract(response: Dict[str, Any]) -> str:
    """Join the text parts of a generateContent response. Ignores parts that are not text."""
    pieces: List[str] = []
    candidates = response.get("candidates")
    for cand in candidates if isinstance(candidates, list) else []:
        content = cand.get("content") if isinstance(cand, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        for part in parts if isinstance(parts, list) else []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                pieces.append(part["text"])
    return "".join(pieces)


def usage_tokens(usage: Any) -> Optional[Tuple[int, int]]:
    """Read (prompt, output) token counts from usageMetadata, or None if unusable.

    Output tokens are candidatesTokenCount plus thoughtsTokenCount, since thinking tokens
    are billed as output. A missing promptTokenCount, or any present count that is not an
    int from 0 to MAX_TOKENS_PER_CALL (bool, float, string, null, negative, huge), makes
    the whole block unusable. Missing candidate or thought counts are zero, as the provider
    omits zero fields.
    """
    if not isinstance(usage, dict) or "promptTokenCount" not in usage:
        return None
    counts = [usage.get(key, 0) for key in
              ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount")]
    if not all(_valid_token_count(value) for value in counts):
        return None
    return counts[0], counts[1] + counts[2]


def call(prompt: str, *, model: str = DEFAULT_MODEL, label: str = "unlabeled",
         system: str = "", config: Optional[Config] = None,
         transport: Optional[Transport] = None, clock: Optional[Clock] = None) -> Dict[str, Any]:
    """Guarded generateContent call.

    Input: prompt text; model name; a label stored in the ledger; optional system text;
    a Config (default Config.from_env()); a transport(url, payload, api_key, timeout) callable
    (default urllib); a clock returning epoch seconds (default time.time).
    Output: dict with text, model_requested, model_reported, price_model, tokens,
    est_cost_usd, day_est_usd, cost_note and ledger_warning (None unless the final row could
    not be written). Raises a GuardError subclass on refusal or failure.

    A refused call (cap, corrupt ledger, unwritable ledger, bad input) never reaches the
    transport and leaves no ledger row. Every call that reaches the transport has a pending
    row written first and a final row written in a finally block.
    """
    cfg = config if config is not None else Config.from_env()
    send = transport if transport is not None else urllib_transport
    now_fn = clock if clock is not None else time.time

    if not isinstance(prompt, str) or not prompt.strip():
        raise BadInput("prompt is empty")
    if not isinstance(system, str):
        raise BadInput("system text must be a string")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model or ""):
        raise BadInput(f"model name {model!r} is not a plain model id")
    if not cfg.api_key:
        raise BadInput("GEMINI_API_KEY is not set")
    validate_config(cfg)
    prices = load_prices(cfg.prices_path)

    # Reserved estimate: UTF-8 bytes bound the input token count for text, plus the
    # configured output allowance. An unknown model fails here, before any spend.
    reserve_in = len(prompt.encode("utf-8")) + len(system.encode("utf-8"))
    if reserve_in > MAX_TOKENS_PER_CALL:
        raise BadInput("prompt is too large to price")
    reserve_usd = estimate_cost(prices, model, reserve_in, cfg.reserve_output_tokens)

    now = now_fn()  # the one clock read for this call; both ledger rows carry it
    if not _valid_number(now):
        raise BadInput("clock returned an invalid time")
    pending: Dict[str, Any] = {
        "call_id": uuid.uuid4().hex,
        "epoch": now,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
        "label": label,
        "model_requested": model,
        "model_reported": "UNKNOWN",
        "price_model": model,
        "prompt_tokens": reserve_in,
        "output_tokens": cfg.reserve_output_tokens,
        "total_tokens": reserve_in + cfg.reserve_output_tokens,
        "est_cost_usd": reserve_usd,
        "token_source": "reserve_estimate",
        "cost_note": COST_LABEL,
        "status": "pending",
    }
    spent = _reserve(cfg, pending, reserve_usd, now)  # nothing sent if this raises

    payload: Dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    url = f"{API_BASE}/{model}:generateContent"

    # The final row starts as a copy of the pending row. Unless the outcome below is
    # known, it keeps the reserved estimate: an interrupted or unreadable call may have
    # been billed.
    final = dict(pending, status="error:INTERRUPTED")
    result: Dict[str, Any] = {}
    try:
        try:
            response = send(url, payload, cfg.api_key, cfg.timeout_s)
        except TransportError as exc:
            code, token = classify_failure(exc.message, exc.status)
            final["status"] = f"error:{token}"
            if exc.status is not None:
                # The provider answered with an HTTP error status. Its billing page says
                # requests failing with 400 or 500 errors are not charged.
                final.update(prompt_tokens=0, output_tokens=0, total_tokens=0,
                             est_cost_usd=0.0, token_source="http_error")
            raise UpstreamError(str(exc), code, token) from None
        except Exception as exc:  # a custom transport that raised something else
            code, token = classify_failure(f"{type(exc).__name__}: {exc}", None)
            final["status"] = f"error:{token}"
            raise UpstreamError(f"transport raised {type(exc).__name__}: {exc}",
                                code, token) from None

        if not isinstance(response, dict):
            final["status"] = "error:MALFORMED_RESPONSE"
            raise UpstreamError(f"response is {type(response).__name__}, not a JSON object "
                                "(the call is counted at its reserved estimate)",
                                EXIT_OUTAGE, "MALFORMED_RESPONSE")
        text = _extract(response)
        reported = response.get("modelVersion")
        reported = reported if isinstance(reported, str) and reported else "UNKNOWN"
        usage = response.get("usageMetadata")
        tokens = usage_tokens(usage)
        if tokens is not None:
            ptok, otok = tokens
            final["token_source"] = "usage_metadata"
        else:
            # No usable usage block: do not record zero spend. 4 characters per token.
            ptok = math.ceil((len(prompt) + len(system)) / 4)
            otok = math.ceil(len(text) / 4)
            final["token_source"] = "char_estimate"
            if usage is not None:
                final["usage_invalid"] = True
        cost, price_model = price_call(prices, model, reported, ptok, otok)
        final.update(model_reported=reported, price_model=price_model, prompt_tokens=ptok,
                     output_tokens=otok, total_tokens=ptok + otok, est_cost_usd=cost)
        if not text.strip():
            final["status"] = "error:EMPTY_RESPONSE"
            raise UpstreamError("empty response: no candidates or no text (the call is in "
                                "the ledger because it was billed)", EXIT_OUTAGE,
                                "EMPTY_RESPONSE")
        final["status"] = "ok"
        result = {
            "text": text,
            "model_requested": model,
            "model_reported": reported,
            "price_model": price_model,
            "tokens": {"prompt": ptok, "output": otok, "total": ptok + otok},
            "est_cost_usd": cost,
            "cost_note": COST_LABEL,
            "ledger_warning": None,
        }
    finally:
        final["day_est_usd"] = spent + final["est_cost_usd"]
        try:
            _finalize(cfg, final)
        except LedgerWriteError as exc:
            # The pending row is on disk, so the call is still counted at its reserved
            # estimate. Report it; do not mask the call's own outcome.
            message = (f"final ledger row not written ({exc}); the call is counted at its "
                       "reserved estimate")
            if result:
                result["ledger_warning"] = message
            else:  # an exception is already on its way out; warn instead of replacing it
                warnings.warn(f"llm-spend-guard: {message}", RuntimeWarning, stacklevel=2)
    result["day_est_usd"] = final["day_est_usd"]
    return result


# --------------------------------------------------------------------------- CLI

def format_usd(value: float) -> str:
    """Format a USD figure with at least 2 and up to 10 decimals, so small caps stay visible."""
    if not _finite(value):
        return f"${value}"
    text = f"{value:.10f}".rstrip("0")
    whole, _, frac = text.partition(".")
    return f"${whole}.{frac.ljust(2, '0')}"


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
            start = day_start(now, cfg.rollover_hour)
            rows = read_ledger(cfg.ledger_path)
            spent = spend_since(rows, start)
            unfinished = sum(1 for row in effective_rows(rows)
                             if row["epoch"] >= start and row.get("status") == "pending")
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(start))
            print(f"ESTIMATED spend since {when}: {format_usd(spent)} of "
                  f"{format_usd(cfg.daily_cap_usd)} cap ({unfinished} unfinalised call(s) "
                  "counted at their reserved estimate)")
            return EXIT_OK
        if args.prompt is None:
            if sys.stdin is None or sys.stdin.isatty():
                print("llm-spend-guard: BAD_INPUT: no prompt given and stdin is a terminal\n"
                      "usage: llm_spend_guard.py PROMPT [--model M]  (or pipe the prompt on "
                      "stdin)", file=sys.stderr)
                return EXIT_BAD_INPUT
            prompt = sys.stdin.read()
        else:
            prompt = args.prompt
        result = call(prompt, model=args.model, label=args.label, system=args.system,
                      config=cfg, transport=transport, clock=clock)
    except GuardError as exc:
        print(f"llm-spend-guard: {exc.token}: {exc}", file=sys.stderr)
        return exc.exit_code
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print(result["text"])
    if result.get("ledger_warning"):
        print(f"llm-spend-guard: warning: {result['ledger_warning']}", file=sys.stderr)
    print(f"[llm-spend-guard] requested={result['model_requested']} "
          f"reported={result['model_reported']} priced_as={result['price_model']} "
          f"tokens={result['tokens']['total']} "
          f"est_cost={format_usd(result['est_cost_usd'])} (ESTIMATED) "
          f"day_total={format_usd(result['day_est_usd'])} (ESTIMATED)", file=sys.stderr)
    return EXIT_OK


# --------------------------------------------------------------------------- selftest

class _FakeTransport:
    """Counts calls and returns a canned response. Used only by tests and the selftest."""

    def __init__(self, response: Any = None, error: Optional[BaseException] = None) -> None:
        self.calls = 0
        self.response = response if response is not None else {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            "modelVersion": "fake-model-version",
        }
        self.error = error

    def __call__(self, url: str, payload: Dict[str, Any], api_key: str,
                 timeout: float) -> Any:
        self.calls += 1
        if self.error:
            raise self.error
        return self.response


_SELFTEST_NOW = time.mktime((2026, 3, 10, 12, 0, 0, 0, 0, -1))
_SELFTEST_RESPONSE = {
    "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
    "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 2000,
                      "thoughtsTokenCount": 3000},
    "modelVersion": "reported-model-version",
}
# 1000 input tokens at $1/1M plus (2000 + 3000) output tokens at $10/1M.
_SELFTEST_EXPECTED_COST = 1000 / 1e6 * 1.0 + 5000 / 1e6 * 10.0


def _write_prices(directory: str) -> str:
    """Write a small price table into directory. Output: its path."""
    path = os.path.join(directory, "prices.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"models": {DEFAULT_MODEL: {"input_per_1m_usd": 1.0, "output_per_1m_usd": 10.0}}},
                  handle)
    return path


def _probe(module: Any, ledger_rows: List[str],
           env_extra: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Drive module.main() end to end against a ledger holding the given lines.

    Input: a module exposing main() (the real one or a modified copy), raw ledger lines,
    extra environment values. Output: {"exit", "transport_calls", "stderr", "rows"} where
    rows is the ledger as parsed JSON after the run. Everything real runs except the
    transport, which is a counting fake, so no HTTP request is made.
    """
    with tempfile.TemporaryDirectory() as tmp:
        ledger = os.path.join(tmp, "ledger.jsonl")
        with open(ledger, "w", encoding="utf-8") as handle:
            handle.write("".join(line + "\n" for line in ledger_rows))
        env = {"GEMINI_API_KEY": "selftest-placeholder", "LLM_SPEND_LEDGER": ledger,
               "LLM_SPEND_DAILY_CAP_USD": "1.00", "LLM_SPEND_PRICES": _write_prices(tmp),
               "LLM_SPEND_RESERVE_OUTPUT_TOKENS": "1000"}
        env.update(env_extra or {})
        fake = _FakeTransport(response=json.loads(json.dumps(_SELFTEST_RESPONSE)))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = module.main(["probe prompt"], environ=env, transport=fake,
                               clock=lambda: _SELFTEST_NOW)
        with open(ledger, "rb") as handle:
            raw = handle.read()
        try:
            rows = _parse_ledger(raw, ledger)
        except LedgerCorrupt:
            rows = []  # the control wrote a bad line on purpose; the exit code is what it checks
    return {"exit": code, "transport_calls": fake.calls, "stderr": err.getvalue(), "rows": rows}


def _row_json(cost: float, epoch: Optional[float] = None, **extra: Any) -> str:
    """One valid ledger line with the given cost, stamped at the selftest clock by default."""
    row = {"epoch": _SELFTEST_NOW if epoch is None else epoch, "est_cost_usd": cost}
    row.update(extra)
    return json.dumps(row)


def _module_copy(name: str, **patches: Any) -> Any:
    """Load a fresh, separate instance of this module and replace named attributes in it.

    Input: a module name for the copy, attribute replacements. Output: the copy. The real
    module is not touched, and nothing depends on the source text, so reformatting the
    code cannot break a control. Raises AttributeError if a patched name does not exist,
    so a control cannot silently patch nothing.
    """
    spec = importlib.util.spec_from_file_location(name, os.path.abspath(__file__))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load a copy of the module")
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    for attr, value in patches.items():
        if not hasattr(copy, attr):
            raise AttributeError(f"module copy has no attribute {attr!r} to replace")
        setattr(copy, attr, value)
    return copy


def selftest() -> int:
    """Run the negative controls. Output: 0 if every control ran and did its job, else 1.

    Each control injects a failure and asserts the mechanism catches it, through the full
    CLI path with a counting fake transport. The last control proves the over-cap control
    can fail: in a separate copy of the module, the cap comparison is replaced with one
    that never refuses, and the same injected row must then reach the transport.
    """
    results: Dict[str, Tuple[bool, str]] = {}
    this = sys.modules[__name__]

    def control(name: str, fn: Callable[[], Tuple[bool, str]]) -> None:
        try:
            results[name] = fn()
        except Exception as exc:  # a control that crashes did not do its job
            results[name] = (False, f"crashed: {type(exc).__name__}: {exc}")

    def refused(got: Dict[str, Any], token: str, want_exit: int = EXIT_REFUSED) -> Tuple[bool, str]:
        ok = (got["exit"] == want_exit and got["transport_calls"] == 0 and token in got["stderr"])
        return ok, (f"exit={got['exit']} (want {want_exit}), transport calls="
                    f"{got['transport_calls']} (want 0), {token} in message={token in got['stderr']}")

    def over_cap() -> Tuple[bool, str]:
        return refused(_probe(this, [_row_json(99.0)]), "BLOCKED_BY_CAP")

    def under_cap() -> Tuple[bool, str]:
        got = _probe(this, [_row_json(0.01)])
        ok = got["exit"] == EXIT_OK and got["transport_calls"] == 1
        return ok, f"exit={got['exit']} (want 0), transport calls={got['transport_calls']} (want 1)"

    def metered() -> Tuple[bool, str]:
        got = _probe(this, [])
        rows = got["rows"]
        pending = [r for r in rows if r.get("status") == "pending"]
        final = [r for r in rows if r.get("status") == "ok"]
        cost = final[0].get("est_cost_usd") if final else None
        total = spend_since(rows, day_start(_SELFTEST_NOW, DEFAULT_ROLLOVER_HOUR))
        checks = {
            "one pending row written before the call": len(pending) == 1,
            "one final row with the same call_id": (len(final) == 1 and len(pending) == 1
                                                    and final[0].get("call_id") == pending[0].get("call_id")),
            "cost includes thinking tokens": cost is not None and math.isclose(cost, _SELFTEST_EXPECTED_COST),
            "model_reported read from the response": bool(final) and
                final[0].get("model_reported") == _SELFTEST_RESPONSE["modelVersion"],
            "day total counts the call once": math.isclose(total, _SELFTEST_EXPECTED_COST),
        }
        failed = [name for name, ok in checks.items() if not ok]
        return (got["exit"] == EXIT_OK and not failed,
                f"exit={got['exit']}, {len(checks) - len(failed)}/{len(checks)} checks"
                + (f"; failed: {', '.join(failed)}" if failed else ""))

    def corrupt_line() -> Tuple[bool, str]:
        return refused(_probe(this, [_row_json(0.01), "{this is not json"]), "LEDGER_CORRUPT")

    def wrong_shape_line() -> Tuple[bool, str]:
        return refused(_probe(this, [json.dumps({"epoch": "yesterday", "est_cost_usd": 0.01})]),
                       "LEDGER_CORRUPT")

    def billed_error_and_pending_rows() -> Tuple[bool, str]:
        error_row = _probe(this, [_row_json(99.0, status="error:EMPTY_RESPONSE", call_id="a")])
        pending_row = _probe(this, [_row_json(99.0, status="pending", call_id="b")])
        ok_error, why_error = refused(error_row, "BLOCKED_BY_CAP")
        ok_pending, why_pending = refused(pending_row, "BLOCKED_BY_CAP")
        return ok_error and ok_pending, f"error row: {why_error}; unfinalised row: {why_pending}"

    def future_row() -> Tuple[bool, str]:
        return refused(_probe(this, [_row_json(99.0, epoch=_SELFTEST_NOW + 3600)]), "BLOCKED_BY_CAP")

    def ledger_write_failure() -> Tuple[bool, str]:
        def disk_full(fd: int, data: bytes) -> None:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        copy = _module_copy("_llm_spend_guard_disk_full", _write_all=disk_full)
        return refused(_probe(copy, []), "LEDGER_WRITE_FAILED")

    def negative_cap() -> Tuple[bool, str]:
        got = _probe(this, [], {"LLM_SPEND_DAILY_CAP_USD": "-1"})
        return refused(got, "BAD_INPUT", EXIT_BAD_INPUT)

    def classification() -> Tuple[bool, str]:
        cases = [
            ("HTTP 503 Service Unavailable, model overloaded", None, (EXIT_OUTAGE, "UPSTREAM_OUTAGE")),
            ("read timed out", None, (EXIT_OUTAGE, "UPSTREAM_OUTAGE")),
            ("You exceeded your current quota, please check your plan and billing details.",
             429, (EXIT_OUTAGE, "UPSTREAM_RATE_LIMIT")),
            ("Your prepayment credits are depleted.", 429, (EXIT_BALANCE, "BALANCE_DEPLETED")),
            ("Payment Required", 402, (EXIT_BALANCE, "BALANCE_DEPLETED")),
            ("model not found", 404, (EXIT_BAD_INPUT, "BAD_INPUT")),
            ("API key not valid", 400, (EXIT_BAD_INPUT, "BAD_INPUT")),
            ("some entirely novel transport error", None, (EXIT_OUTAGE, "UPSTREAM_OUTAGE")),
        ]
        bad = [(msg, classify_failure(msg, st), want) for msg, st, want in cases
               if classify_failure(msg, st) != want]
        return not bad, f"{len(cases) - len(bad)}/{len(cases)} injected failures mapped correctly" + (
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
        real = _probe(this, [_row_json(99.0)])
        copy = _module_copy("_llm_spend_guard_no_cap",
                            enforce_cap=lambda spent, reserve, cap: None)
        broken = _probe(copy, [_row_json(99.0)])
        real_ok = real["exit"] == EXIT_REFUSED and real["transport_calls"] == 0
        # The copy must fail THROUGH the cap check: the call goes out instead of being refused.
        copy_fails = broken["exit"] == EXIT_OK and broken["transport_calls"] == 1
        return real_ok and copy_fails, (
            f"real guard: exit={real['exit']} calls={real['transport_calls']}; "
            f"cap check replaced: exit={broken['exit']} calls={broken['transport_calls']} "
            "(want the over-cap row to slip through)")

    control("1 over-cap row refused before transport", over_cap)
    control("2 under-cap ledger is allowed through", under_cap)
    control("3 allowed call is metered: pending and final rows, exact cost", metered)
    control("4 corrupt ledger line refused", corrupt_line)
    control("5 non-record ledger line refused", wrong_shape_line)
    control("6 billed error rows and unfinalised rows count", billed_error_and_pending_rows)
    control("7 future-stamped row counts", future_row)
    control("8 ledger write failure refuses before sending", ledger_write_failure)
    control("9 negative cap refused", negative_cap)
    control("10 upstream failures map to exit codes", classification)
    control("11 day rollover boundary", rollover)
    control("12 mutation: control fails when the cap check is replaced", mutation)

    expected = 12
    failed = [name for name, (ok, _) in results.items() if not ok]
    for name, (ok, detail) in results.items():
        print(f"[{'ok' if ok else 'FAIL'}] control {name}: {detail}")
    if len(results) != expected or failed:
        print(f"SELFTEST FAIL: {len(results)}/{expected} controls ran, {len(failed)} failed",
              file=sys.stderr)
        return EXIT_INTERNAL
    print(f"SELFTEST PASS: {expected}/{expected} controls ran and each did its job")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
