# LangSmith tracing

IngredientsBuddy can send a trace of every LLM call to [LangSmith](https://smith.langchain.com).
It is **off by default**. With the settings below unset, the app creates no LangSmith client and
makes no LangSmith network calls.

## Turning it on

In production, set these in `deploy/.env` (compose passes the whole file to the app). Locally they
must be real environment variables, like `OPENAI_API_KEY`: the app's own `.env` loading only reads
`IB_*` settings. Machine-wide LangSmith variables apply to every project on the machine, so set
`LANGSMITH_PROJECT` per project or rely on the `ingredientsbuddy` default.

| Variable | Value |
|---|---|
| `LANGSMITH_TRACING` | `true` |
| `LANGSMITH_API_KEY` | a key from LangSmith → Settings → API Keys (never commit it) |
| `LANGSMITH_PROJECT` | optional: the LangSmith project runs go to. Defaults to `ingredientsbuddy` (LangSmith creates it on the first run) |
| `LANGSMITH_ENDPOINT` | optional: only for EU (`https://eu.api.smith.langchain.com`) or self-hosted LangSmith |

Both `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are needed. Either one alone leaves tracing off.
Restart the app (`docker compose -f deploy/compose.prod.yml up -d app`) after changing them.

## What shows up

| Trace | Where it comes from | Child runs |
|---|---|---|
| `scan` | one product page that needed scoring (`run_scan`). Input: the barcode only | the research and alias-check runs that scan triggered |
| `research ingredient` | one research call (`ClaudeIngredientLLM` / `OpenAIIngredientLLM`). Input: the ingredient name and model | the model call |
| `same ingredient` | one alias check. Input: the two ingredient names | the model call |
| `dual research` | one name in `ib seed` | both models' `research ingredient` runs |

The model calls themselves are traced by LangSmith's own SDK wrappers
(`langsmith.wrappers.wrap_openai` for the OpenAI Responses API, `wrap_anthropic` for Claude
`messages` / `beta.messages`). Each shows the model, input/output and reasoning token counts,
latency, and any error. `ib research`, `ib retry-pending`, `ib benchmark` and the other CLI
commands produce the same runs, and LangSmith flushes them before the command exits.

## What is sent

By default, LangSmith receives the full prompt and answer text of each call:

- the research system prompt (`src/ingredientsbuddy/prompts/research_system.md`, which is public),
- the ingredient name from a US food label (public Open Food Facts data),
- the model's JSON draft (the ingredient record the site publishes anyway),
- for a scan, the product barcode.

No visitor data is sent: no IP address, no request headers, no admin password, no API keys. The
app handles no accounts or other personal data.

## Hiding content

To send only metadata (run names, model, token counts, timings and errors), with no prompt or
answer text:

```
LANGSMITH_HIDE_INPUTS=true
LANGSMITH_HIDE_OUTPUTS=true
```

LangSmith's client reads these itself and blanks the inputs and outputs before they leave the
server. `LANGSMITH_HIDE_METADATA=true` also blanks metadata.

## Failure behaviour

Tracing never breaks a request. If the LangSmith client can't be created (for example, a bad
endpoint), the app logs a warning and runs untraced. If LangSmith is down, runs are posted from a
background thread that logs the failure. The scan and the LLM call go ahead as normal. LLM errors
still raise `LLMUnavailable` exactly as before; they also appear on the trace as errors.

The code lives in `src/ingredientsbuddy/tracing.py`, and the tests in `tests/test_tracing.py` use
fakes and make no network calls.
