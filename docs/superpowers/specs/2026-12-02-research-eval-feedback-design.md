# Research eval feedback: a paired comparison on live traffic

## Why

Earlier reviews turned research failures into a list of known mistakes: allergen words in a name
that never reach the allergen lists, "source unclear" set on salt and citric acid, wheat without
gluten. This change turns those mistakes into code checks that run on every new ingredient. When a
check fails, the model gets one retry with the failure messages. The question is whether that
feedback makes the stored answer better, and what it costs in spend, latency and review-queue load.
Only real traffic can answer that. Model choice was already settled offline on the gold set.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| Random split (each new ingredient gets one arm, by name hash) | a true A/B, but it halves a small sample (only new ingredients enter) and adds ingredient-difficulty noise | rejected |
| **Paired** (every ingredient runs through both) | the evals arm *is* the plain agent plus checks and a retry, so the plain answer is the first draft and costs nothing extra. Only one answer can be published, so effects after publishing can't be compared | **chosen** |
| Two full agents per ingredient | doubles every call for no extra information | rejected |

## Design

- `checks.py` holds the checks. Each one is a pure function of `(name, draft)` that returns a
  failure message or `None`. They are deterministic, cheap, and never raise (a crashing check is
  recorded as an error, not a failure).
- `CheckedResearchLLM` wraps the production research client and is chosen by
  `IB_RESEARCH_CHECKS`:
  - `off`: no checks, today's behaviour.
  - `shadow` (the default): checks run and are traced. Nothing else changes. This gives the baseline
    failure rate.
  - `retry`: the treatment. A failure triggers one retry. The retry's user message carries the
    previous answer and the failure messages. The published answer is:
    - the first draft when it passes;
    - the retry when it passes;
    - otherwise the best draft available, with a review note listing the failed checks. The review
      note puts it on the admin review list.

    If the retry raises `LLMUnavailable` (for example the scan timeout), the first draft is kept with
    a review note. The usage covers both calls.
- Only the production research path is wrapped: the scan path, `ib retry-pending`,
  `backfill-labels` and `ib research`. Seeding (`DualResearchLLM`) and the benchmark are unchanged.
- **Allergen safety:** the checks only add retries and review notes. They never remove an allergen.
  The site's source-word allergen backstop (`allergens.research_hits`) still applies in both arms.

## The checks (version `checks-v1`)

1. `answered`: the model returned a usable draft (no refusal, truncation or invalid JSON).
2. `keeps_source_words`: allergen source words in the label name stay in `canonical_name` ("soy
   lecithin" must not become "lecithin").
3. `name_allergens_flagged`: an allergen word in the name is in `allergens_definite` or
   `allergens_possible`.
4. `source_allergens_flagged`: an allergen word in `source_materials` is flagged.
5. `wheat_brings_gluten`: wheat brings gluten into the same list or a stronger one.
6. `unclear_has_no_definite`: when `source_unclear` is true, every definite allergen is carried by
   every listed source.
7. `unclear_only_when_several_sources`: `source_unclear` is false for the prompt's named "false"
   examples (salt, baking soda, citric acid and so on) and whenever only one source is listed.

## Trace fields (the `checked research` run, parent of the model calls)

- **Inputs:** `name`, `model`, `mode`, `experiment`.
- **Outputs:**
  - setup: `experiment`, `checks_version`, `mode`, `model`, `prompt_version` (sha256 of the system
    prompt, first 12 characters), `reasoning_effort`;
  - checks: `checks` (each check: pass, or its failure message, for the first draft) and
    `failed_checks`;
  - retry: `attempts`, `retry_failed_checks`, `fixed_by_retry`, `answers_differ`;
  - drafts: `first_draft` and `final`;
  - result: `outcome` (`published`, `review` or `no_answer`), `cost_usd` (all attempts) and
    `latency_ms` (all attempts).

The primary metric is graded quality where the answers differ (filter `answers_differ = true`),
graded by the owner or an LLM judge. Attaching those grades as LangSmith feedback is a follow-up.

## Running it

1. Deploy with the default (`shadow`) and collect baseline failure rates.
2. Write down the start date, then set `IB_RESEARCH_CHECKS=retry` in `deploy/.env` and restart the
   app.
3. Report results as "running, early results" until there are enough graded differences to call.
