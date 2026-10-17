# llm-spend-guard

A single-file Python wrapper around the Gemini `generateContent` API that refuses to make a call once an estimated daily spend cap has been reached, and writes one ledger line per call.

Python 3.9+, standard library only. The tests run offline and need no API key.

## Why

An unattended script or agent holding an API key can spend money with nobody watching. A cap that is checked after the fact, or that quietly treats a broken record as "nothing spent", does not help. This tool does three things:

- Refuses before spending. The cap is checked before the HTTP request is built. A refused call costs nothing.
- Meters honestly. Every call appends a ledger line with token counts and an estimated cost, and records which model the response says answered, or `UNKNOWN`. It never copies the requested model into that field.
- Says when a number is an estimate. Every cost is labelled `ESTIMATED`. The prices come from a file you edit.

## Usage

```bash
export GEMINI_API_KEY=...           # the only place the key is read from
python3 llm_spend_guard.py "Summarise this in one line" --model gemini-2.5-flash
python3 llm_spend_guard.py --status # estimated spend so far in the current budget day
python3 llm_spend_guard.py --json "Hello"   # full result as JSON
echo "prompt from stdin" | python3 llm_spend_guard.py
```

As a library:

```python
from llm_spend_guard import call, Config, GuardError

try:
    result = call("Say hello", model="gemini-2.5-flash", label="greeting",
                  config=Config.from_env())
    print(result["text"], result["est_cost_usd"], result["model_evidenced"])
except GuardError as exc:
    print(exc.token, exc.exit_code, exc)
```

`call()` takes `transport=` (a callable `(url, payload, api_key, timeout) -> dict`) and `clock=` (a callable returning epoch seconds). The tests pass fakes for both, so nothing makes a real HTTP request or touches the wall clock.

## Config

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | none, required | API key. No other lookup path exists. |
| `LLM_SPEND_DAILY_CAP_USD` | `1.00` | Cap on estimated spend per budget day. `0` refuses every call. |
| `LLM_SPEND_LEDGER` | `./spend-ledger.jsonl` | Ledger path, relative to the working directory. |
| `LLM_SPEND_DAY_ROLLOVER_HOUR` | `3` | Local hour at which the budget day starts (0 to 23). |
| `LLM_SPEND_PRICES` | `prices.json` beside the module | Price table path. |

`prices.json` holds USD per 1M tokens, input and output, per model. The shipped numbers are placeholders for two example models. Check them against the provider's price page before trusting any figure. A model with no entry is refused, because a call that cannot be priced cannot be capped.

The budget day runs from the rollover hour to the next one in local time, so the default day revolves at 03:00, not midnight. Spend made at 01:00 counts toward the previous day.

## Exit codes

| Code | Token | Meaning |
|---|---|---|
| 0 | | Call made and logged. |
| 3 | `BLOCKED_BY_CAP` | Estimated spend is at or over the cap. Nothing was sent. |
| 3 | `LEDGER_CORRUPT` | A ledger line is unreadable, so spend is unknown. Nothing was sent. |
| 3 | `LEDGER_WRITE_FAILED` | The ledger cannot be appended to. Nothing was sent. |
| 4 | `BALANCE_DEPLETED` | The error text mentions billing, balance or credits. Retrying will not help; someone has to add funds. |
| 5 | `UPSTREAM_OUTAGE`, `UPSTREAM_RATE_LIMIT`, `EMPTY_RESPONSE` | Provider-side failure, timeout or rate limit. Retry later. |
| 6 | `BAD_INPUT` | Empty prompt, unknown model, missing key, bad config, or an HTTP 4xx. |

Exit 4 needs a billing word in the error text. A bare HTTP 429 is classed as a rate limit (5), because a rate limit clears itself and a dead balance does not. `classify_failure(message, status)` is the function that does this mapping and is the one place to adjust it. Unrecognised errors are classed as retryable outages (5).

## Ledger

One JSON object per line. Fields: `epoch`, `ts` (local time with offset), `label`, `model_requested`, `model_evidenced`, `prompt_tokens`, `output_tokens`, `total_tokens`, `est_cost_usd`, `day_est_usd` (running total including this call), `cost_note`, `status`, and `token_source` on calls that reached the provider.

- `model_evidenced` is `modelVersion` from the response, or `UNKNOWN` if the response lacks it.
- Output tokens include thinking tokens, since they are billed as output.
- If a response has no usage block, tokens are estimated at 4 characters each and `token_source` says `char_estimate`. Cost is not recorded as zero.
- A failed provider call is logged with zero tokens and `status` of `error:<token>`, because a timeout may still have been billed. A refused call is not logged.
- The whole ledger is read on every call. A single bad line, anywhere in the file, refuses the call. This is on purpose: treating an unreadable ledger as zero spend would turn a corrupted file into an unlimited budget. Repair or move the file to continue.
- Rows stamped in the future (clock skew) count toward today's total, which errs toward refusing.

## The negative-control idea

A check that cannot fail tells you nothing. A cap guard that has never been seen refusing might be wired to nothing. `--selftest` plants the failure and requires the guard to catch it, through the real code path:

1. A ledger with an over-cap row is planted; the full CLI path must exit 3 and a counting fake transport must show zero calls.
2. The same path with an under-cap row must go through, so control 1 is not passing just because the guard always refuses.
3. A corrupt ledger line must refuse.
4. Planted upstream error strings must map to the right exit codes.
5. Mutation: a copy of the module is built with the cap comparison switched off, and the same planted row must now reach the transport. If the control still passed on the broken copy, it would be proving nothing, and the selftest fails.

The selftest also fails if fewer controls ran than expected.

```bash
python3 -B llm_spend_guard.py --selftest
python3 -B test_llm_spend_guard.py
```

## Limits

- Costs are estimates from token counts and a price table you maintain. They are not receipts and will not match the provider's bill exactly.
- The cap is checked before a call, not after. The call that crosses the cap is allowed, so the day can end above the cap by up to one call.
- A local ledger does not stop another process from using the same key. It meters only calls made through this tool.
- There is no file locking. Two processes appending at once could both pass the check before either writes.
- If the response reports a model that has an entry in the price table, that entry is used; otherwise the requested model's price is used. A silently substituted model with different pricing is only caught if it appears in the table.
- Prompts and responses are not written to the ledger.
