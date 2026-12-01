# llm-spend-guard

![tests](https://github.com/sagespence/llm-spend-guard/actions/workflows/test.yml/badge.svg)

A single-file Python wrapper around the Gemini `generateContent` API that refuses to make a call once an estimated daily spend cap would be exceeded, and records every attempted call in a JSONL ledger.

Python 3.9+, standard library only. The tests run offline and need no API key. Ledger locking uses `fcntl`, so concurrent use is only safe on POSIX systems (Linux, macOS).

## What a refusal looks like

Ten calls start at once against a $0.10 cap. Each call reserves about $0.02 before it is sent, so four fit and six are refused. A fake transport stands in for Gemini, so this needs no API key and makes no HTTP request. Save it as `race.py` in the repo folder:

```python
import time
from concurrent.futures import ThreadPoolExecutor
from llm_spend_guard import call, Config, GuardError

def fake_gemini(url, payload, api_key, timeout):
    time.sleep(0.5)  # every call is in flight at once
    return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2},
            "modelVersion": "gemini-2.5-flash"}

cfg = Config.from_env({"GEMINI_API_KEY": "not-a-real-key",
                       "LLM_SPEND_DAILY_CAP_USD": "0.10"})

def one(i):
    try:
        call("hello", model="gemini-2.5-flash", label=f"job{i}",
             config=cfg, transport=fake_gemini)
        return "sent"
    except GuardError as exc:
        return exc.token

with ThreadPoolExecutor(10) as pool:
    results = list(pool.map(one, range(10)))
print(results.count("sent"), "sent,", results.count("BLOCKED_BY_CAP"), "refused")
```

```
$ python3 race.py
4 sent, 6 refused
```

With the cap set to `1.00` the same script prints `10 sent, 0 refused`.

If the spend log cannot be written, the call is refused and nothing is sent. Run on macOS, where `/` is read-only:

```
$ GEMINI_API_KEY=not-a-real-key LLM_SPEND_LEDGER=/no/such/dir/ledger.jsonl python3 llm_spend_guard.py "hello"; echo "exit $?"
llm-spend-guard: LEDGER_WRITE_FAILED: ledger /no/such/dir/ledger.jsonl cannot be opened for append: [Errno 30] Read-only file system: '/no'; refusing before the call
exit 3
```

## Why

An unattended script or agent holding an API key can spend money with nobody watching. A cap that is checked after the fact, or that quietly treats a broken record as "nothing spent", does not help. This tool:

- Refuses before spending. The cap is checked, and the call's estimated cost is written to the ledger, before the HTTP request is sent. A refused call costs nothing.
- Counts every call that was sent. A pending row goes to disk before the request and a final row after it, in a `finally` block. A crash, a timeout, a truncated body or a malformed response cannot leave a sent call out of the total.
- Holds under concurrency. The read, the cap check and the pending row are one step under an exclusive file lock, so parallel processes sharing a ledger cannot all pass the check at once.
- Says when a number is an estimate. Every cost is labelled `ESTIMATED`. The prices come from a file you edit.

Or install it as a command: `pip install git+https://github.com/sagespence/llm-spend-guard`

## Usage

```bash
export GEMINI_API_KEY=...           # the only place the key is read from
python3 llm_spend_guard.py "Summarise this in one line" --model gemini-2.5-flash
python3 llm_spend_guard.py --status # estimated spend so far in the current budget day
python3 llm_spend_guard.py --json "Hello"   # full result as JSON
echo "prompt from stdin" | python3 llm_spend_guard.py
```

With no prompt argument the prompt is read from stdin. If stdin is a terminal the tool prints a usage line and exits 6 instead of waiting for input.

As a library:

```python
from llm_spend_guard import call, Config, GuardError

try:
    result = call("Say hello", model="gemini-2.5-flash", label="greeting",
                  config=Config.from_env())
    print(result["text"], result["est_cost_usd"], result["model_reported"])
except GuardError as exc:
    print(exc.token, exc.exit_code, exc)
```

`call()` takes `transport=` (a callable `(url, payload, api_key, timeout) -> dict`) and `clock=` (a callable returning epoch seconds). The tests pass fakes for both, so nothing makes a real HTTP request or touches the wall clock. `repr(Config)` leaves out the API key.

## Config

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | none, required | API key. No other lookup path exists. |
| `LLM_SPEND_DAILY_CAP_USD` | `1.00` | Cap on estimated spend per budget day. `0` refuses every call. Negative, non-finite or non-numeric values are refused. |
| `LLM_SPEND_LEDGER` | `./spend-ledger.jsonl` | Ledger path, relative to the working directory. |
| `LLM_SPEND_DAY_ROLLOVER_HOUR` | `3` | Local hour at which the budget day starts (0 to 23). |
| `LLM_SPEND_PRICES` | `prices.json` beside the module | Price table path. |
| `LLM_SPEND_RESERVE_OUTPUT_TOKENS` | `8192` | Output tokens assumed for a call before its real usage is known. |

`prices.json` holds USD per 1M tokens, input and output, per model. The shipped numbers are placeholders for two example models. Check them against the provider's price page before trusting any figure. A model with no entry is refused, because a call that cannot be priced cannot be capped.

The budget day runs from the rollover hour to the next one in local time, so the default day revolves at 03:00, not midnight. Spend made at 01:00 counts toward the previous day.

## How the cap is enforced

1. Before the call, a reserved estimate is computed: the prompt and system text's UTF-8 byte count as input tokens (an upper bound for text), plus `LLM_SPEND_RESERVE_OUTPUT_TOKENS` output tokens, priced at the requested model.
2. Under an exclusive `flock` on the ledger, the whole ledger is read, today's spend is summed, and the call is refused if today's spend plus the reserved estimate would exceed the cap. Otherwise a `pending` row carrying the reserved estimate is appended and fsynced. The lock is released before the API call.
3. If the pending row cannot be written (full disk, read-only file, bad directory), the call is refused with `LEDGER_WRITE_FAILED` and nothing is sent. A partly written line is truncated away.
4. After the call, in a `finally` block, a final row with the same `call_id` is appended. In every total, the final row replaces the pending row, so a call is counted once.
5. If the process is killed before step 4, the pending row stays and is counted at its reserved estimate. If only the final write fails, the pending row still counts; a successful call returns with `ledger_warning` set, and a failed one emits a `RuntimeWarning` beside its own error.

The cap is a ceiling on reserved estimates. A call whose real output exceeds the reserve is finalised at its real cost, so the day can end above the cap by the amount that calls in flight overran their reserves. Raise `LLM_SPEND_RESERVE_OUTPUT_TOKENS` to shrink that margin; a larger reserve also means fewer calls can be in flight at once.

## Exit codes

| Code | Token | Meaning |
|---|---|---|
| 0 | | Call made and logged. |
| 1 | | `--selftest` failed, or an unexpected internal error (Python traceback). |
| 2 | | Command line usage error (unknown flag), from argparse. |
| 3 | `BLOCKED_BY_CAP` | Estimated spend plus this call's reserve would exceed the cap. Nothing was sent. |
| 3 | `LEDGER_CORRUPT` | A ledger line is unreadable, so spend is unknown. Nothing was sent. |
| 3 | `LEDGER_WRITE_FAILED` | The pending row could not be written. Nothing was sent. |
| 4 | `BALANCE_DEPLETED` | HTTP 402, or explicit prepaid-balance wording (`prepayment`, `prepaid`, `credits depleted`, `balance`). Retrying will not help; someone has to add funds. |
| 5 | `UPSTREAM_RATE_LIMIT` | HTTP 429 or `RESOURCE_EXHAUSTED` without prepaid-balance wording. Retry later. |
| 5 | `UPSTREAM_OUTAGE`, `EMPTY_RESPONSE`, `MALFORMED_RESPONSE` | Provider-side failure, timeout, truncated body, or a response that is not usable. Retry later. |
| 6 | `BAD_INPUT` | Empty prompt, no prompt on a terminal, unknown model, missing key, bad config, or an HTTP 4xx other than 402, 408, 425 and 429. |

The word "billing" alone never maps to exit 4: Gemini's ordinary quota message says "check your plan and billing details", and that is a rate limit. `classify_failure(message, status)` does this mapping and is the one place to adjust it. Unrecognised errors are classed as retryable outages (5).

## Ledger

One JSON object per line, two lines per sent call. Fields: `call_id`, `epoch` (when the call started; both rows carry it), `ts` (local time with offset), `label`, `model_requested`, `model_reported`, `price_model`, `prompt_tokens`, `output_tokens`, `total_tokens`, `est_cost_usd`, `day_est_usd` (today's total including this call), `token_source`, `cost_note`, `status`, and `usage_invalid` when the response carried a usage block that could not be used.

- `status` is `pending` on the first row, then `ok` or `error:<token>` on the final row. `error:INTERRUPTED` means the call was cut off (for example Ctrl-C) during the request.
- `model_reported` is `modelVersion` from the response, or `UNKNOWN` if the response lacks it. It is never copied from the requested model.
- The call is priced at the higher of the requested model's price and the reported model's price (`price_model` names which). A response cannot lower its own price by naming a cheaper model. A reported model with no price table entry is priced as the requested model.
- `token_source` says where the token counts came from:
  - `reserve_estimate`: the pending row, and any final row whose outcome is unknown (timeout, connection error, truncated or malformed body, a transport that raised, an interruption). These keep the reserved estimate, since the call may have been billed.
  - `usage_metadata`: the response's usage block. Output tokens include thinking tokens, since they are billed as output.
  - `char_estimate`: the response had no usable usage block (missing, or a count that is not a non-negative integer). Tokens are estimated at 4 characters each. Cost is not recorded as zero, and is never negative or non-finite.
  - `http_error`: the provider answered with an HTTP error status. Recorded at $0, because Google's Gemini billing page states that requests failing with 400 or 500 errors are not charged.
- An empty response with a usage block is billed per its usage and logged as `error:EMPTY_RESPONSE`. Error rows count toward the cap like `ok` rows.
- A refused call is not logged.
- The whole ledger is read on every call. A single bad line anywhere in the file (bad JSON, a missing, negative, non-finite or too-large-for-a-float `epoch` or `est_cost_usd`, a non-string `call_id` or `status`) refuses the call. This is on purpose: treating an unreadable ledger as zero spend would turn a corrupted file into an unlimited budget. Repair or move the file to continue.
- Rows stamped in the future (clock skew) count toward today's total, which errs toward refusing.
- Rows without a `call_id` (for example written by hand) are counted as they are.

## Negative controls

A check that cannot fail tells you nothing. A cap guard that has never been seen refusing might be wired to nothing. `--selftest` injects each failure and requires the guard to catch it. Controls 1 to 9 and 12 run through the full CLI path, with a counting fake transport in place of HTTP. Controls 10 and 11 call the failure classifier and the day-boundary function directly:

1. A ledger with an over-cap row must exit 3 with zero transport calls.
2. The same path with an under-cap row must go through, so control 1 is not passing just because the guard always refuses.
3. An allowed call must be metered: one pending row and one final row with the same `call_id`, an exact cost that includes thinking tokens, `model_reported` read from the response, and a day total that counts the call once.
4. A corrupt ledger line must refuse.
5. A ledger line that is valid JSON but not a spend record must refuse.
6. An over-cap `error:EMPTY_RESPONSE` row and an over-cap unfinalised `pending` row must each refuse.
7. An over-cap row stamped in the future must refuse.
8. With ledger writes failing (ENOSPC, in a separate copy of the module), the call must exit 3 with `LEDGER_WRITE_FAILED` and zero transport calls.
9. A negative cap must exit 6 with zero transport calls.
10. Injected upstream error strings and statuses must map to the right exit codes.
11. Day rollover boundaries must fall on the configured local hour.
12. Mutation: a separate copy of the module is loaded with `enforce_cap` replaced by a function that never refuses, and the over-cap row from control 1 must now reach the transport. If control 1 still passed against that copy, it would be proving nothing, and the selftest fails.

The selftest also fails if fewer controls ran than expected.

```bash
python3 -B llm_spend_guard.py --selftest
python3 -B test_llm_spend_guard.py
```

The unit tests add a multiprocess race (20 processes, 0.5 s fake latency, $1.00 cap) that checks only the calls that fit under the cap are sent.

## Limits

- Costs are estimates from token counts and a price table you maintain. They are not receipts and will not match the provider's bill exactly.
- The cap bounds reserved estimates, not final costs. See "How the cap is enforced" for the overrun margin.
- Locking needs `fcntl`. On platforms without it (Windows), the tool warns once and runs unlocked, and concurrent processes sharing a ledger can exceed the cap. Locking is also only as good as the filesystem's `flock`; remote filesystems may not honour it.
- A local ledger does not stop another process from using the same key. It meters only calls made through this tool.
- Each call reads the whole ledger. Rotate or archive old ledgers if the file grows large.
- Prompts and responses are not written to the ledger.

## License

MIT. See [LICENSE](LICENSE).
