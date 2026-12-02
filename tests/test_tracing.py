"""LangSmith tracing: off by default (no client, no wrapping), on wraps the SDK clients. No network."""

import json

import anthropic
import langsmith
import openai
import pytest
from fakes import make_draft

from ingredientsbuddy import tracing
from ingredientsbuddy.config import Settings
from ingredientsbuddy.llm import ClaudeIngredientLLM
from ingredientsbuddy.llm_openai import OpenAIIngredientLLM
from ingredientsbuddy.research import DualResearchLLM

LS_VARS = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT", "LANGCHAIN_TRACING_V2")


class FakeLangSmith:
    """Stands in for langsmith.Client: records runs instead of posting them."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.created: list[dict] = []
        self.updated: list[dict] = []
        self.tracing_queue = None

    def create_run(self, **run):
        if self.fail:
            raise ConnectionError("LangSmith is down")
        self.created.append(run)

    def update_run(self, run_id, **run):
        if self.fail:
            raise ConnectionError("LangSmith is down")
        self.updated.append({"id": run_id, **run})

    def flush(self) -> None:
        pass

    def __getattr__(self, name):  # anything else the SDK asks for is a no-op
        return lambda *a, **k: None


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in LS_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(tracing, "_client", None)


def settings() -> Settings:
    return Settings(database_url="postgresql://x", admin_password="x", off_user_agent="x", site_url="http://x")


def no_client(*a, **k):
    raise AssertionError("a LangSmith client was created with tracing off")


def turn_on(monkeypatch, fake: FakeLangSmith) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-test-placeholder")
    monkeypatch.setenv("LANGSMITH_PROJECT", "ib-tests")
    monkeypatch.setattr(langsmith, "Client", lambda *a, **k: fake)


# A real OpenAI SDK client whose HTTP goes to a stub transport (respx-free, no network).
def openai_reply(status: int = 200):
    draft = make_draft("salt").model_dump_json()
    body = {
        "id": "resp_1", "object": "response", "created_at": 0, "status": "completed", "model": "gpt-6-luna",
        "output": [{"type": "message", "id": "m1", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": draft, "annotations": []}]}],
        "usage": {"input_tokens": 120, "output_tokens": 40, "total_tokens": 160,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 10}},
        "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
    }

    def handler(request):
        import httpx

        return httpx.Response(status, json=body if status == 200 else {"error": {"message": "boom"}})

    import httpx

    return openai.OpenAI(api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_off_by_default_no_client_and_clients_untouched(monkeypatch):
    monkeypatch.setattr(langsmith, "Client", no_client)
    oa, an = openai.OpenAI(api_key="test"), anthropic.Anthropic(api_key="test")
    assert not tracing.enabled()
    assert tracing.wrap_openai(oa) is oa and tracing.wrap_anthropic(an) is an
    assert OpenAIIngredientLLM("gpt-6-luna", "medium", settings(), client=oa).client is oa
    assert ClaudeIngredientLLM(settings(), client=an).client is an
    assert tracing.traced("x")(lambda v: v + 1)(1) == 2
    assert tracing._client is None


def test_project_defaults_to_ingredientsbuddy(monkeypatch):
    import os

    turn_on(monkeypatch, FakeLangSmith())
    monkeypatch.delenv("LANGSMITH_PROJECT")
    tracing.client()
    assert os.environ["LANGSMITH_PROJECT"] == "ingredientsbuddy"


def test_tracing_flag_without_key_stays_off(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(langsmith, "Client", no_client)
    oa = openai.OpenAI(api_key="test")
    assert not tracing.enabled()
    assert tracing.wrap_openai(oa) is oa


def test_off_research_call_makes_no_langsmith_client(monkeypatch):
    monkeypatch.setattr(langsmith, "Client", no_client)
    draft, usage = OpenAIIngredientLLM("gpt-6-luna", "medium", settings(), client=openai_reply()).research("salt")
    assert draft.canonical_name == "salt" and usage.input_tokens == 120


def test_on_wraps_both_clients(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    oa, an = openai.OpenAI(api_key="test"), anthropic.Anthropic(api_key="test")
    raw_create, raw_beta = oa.responses.create, an.beta.messages.create
    assert OpenAIIngredientLLM("gpt-6-luna", "medium", settings(), client=oa).client.responses.create is not raw_create
    assert ClaudeIngredientLLM(settings(), client=an).client.beta.messages.create is not raw_beta
    # wrapping is idempotent: a client shared by two adapters is not traced twice
    again = OpenAIIngredientLLM("gpt-6-luna", "medium", settings(), client=oa).client
    assert again.responses.create is oa.responses.create


def test_on_records_a_research_trace_with_model_and_tokens(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    draft, _ = OpenAIIngredientLLM("gpt-6-luna", "medium", settings(), client=openai_reply()).research("salt")
    assert draft.canonical_name == "salt"
    tracing.client().flush()
    import os

    assert os.environ["LANGSMITH_PROJECT"] == "ib-tests"  # an explicit project wins over the default
    runs = {r["name"]: r for r in fake.created}
    assert "research ingredient" in runs
    assert runs["research ingredient"]["inputs"] == {"name": "salt", "model": "gpt-6-luna", "retry": False}
    llm_runs = [r for r in fake.created if r.get("run_type") == "llm"]
    assert llm_runs and llm_runs[0]["parent_run_id"] == runs["research ingredient"]["id"]
    outputs = json.dumps([u.get("outputs") for u in fake.updated] + [r.get("outputs") for r in fake.created], default=str)
    assert "120" in outputs and "40" in outputs  # token counts reach LangSmith


def test_langsmith_down_never_breaks_a_call(monkeypatch):
    turn_on(monkeypatch, FakeLangSmith(fail=True))
    draft, usage = OpenAIIngredientLLM("gpt-6-luna", "medium", settings(), client=openai_reply()).research("salt")
    assert draft.canonical_name == "salt" and usage.output_tokens == 40


def test_client_creation_failure_leaves_clients_untraced(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-test-placeholder")

    def broken(*a, **k):
        raise ValueError("bad endpoint")

    monkeypatch.setattr(langsmith, "Client", broken)
    oa = openai.OpenAI(api_key="test")
    assert tracing.wrap_openai(oa) is oa
    assert tracing.traced("x")(lambda: "ok")() == "ok"


def test_errors_still_raise_as_before_when_on(monkeypatch):
    turn_on(monkeypatch, FakeLangSmith())
    llm = OpenAIIngredientLLM("gpt-6-luna", "medium", settings(), client=openai_reply(status=500))
    from ingredientsbuddy.llm import LLMUnavailable

    with pytest.raises(LLMUnavailable):
        llm.research("salt")


def test_dual_research_nests_both_model_runs(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)

    class Model:
        def __init__(self, model_id):
            self.model_id = model_id

        @tracing.traced("research ingredient", inputs=lambda self, name: {"name": name})
        def research(self, name):
            from ingredientsbuddy.llm import Usage

            return make_draft(name), Usage(self.model_id, 1, 1)

    dual = DualResearchLLM(Model("gpt-6-luna"), Model("claude-haiku-5-5"))
    dual.research("salt")
    tracing.client().flush()
    parent = next(r for r in fake.created if r["name"] == "dual research")
    children = [r for r in fake.created if r["name"] == "research ingredient"]
    assert len(children) == 2 and all(c["parent_run_id"] == parent["id"] for c in children)


def all_runs_json(fake: FakeLangSmith) -> str:
    return json.dumps(fake.created + fake.updated, default=str)


def metadata(run: dict) -> dict:
    return (run.get("extra") or {}).get("metadata") or {}


def test_traced_thread_puts_the_run_in_the_barcode_thread(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    fn = tracing.traced("scan", inputs=lambda code: {"code": code}, thread=lambda code: code)(lambda code: "ok")
    assert fn("0123") == "ok"
    tracing.client().flush()
    run = next(r for r in fake.created if r["name"] == "scan")
    assert metadata(run)["thread_id"] == "0123"


def test_traced_outputs_picks_what_is_recorded(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    fn = tracing.traced("label read", outputs=lambda result: {"status": result["status"]})(
        lambda: {"status": 200, "secret_text": "PHOTO-TEXT"}
    )
    fn()
    tracing.client().flush()
    assert "PHOTO-TEXT" not in all_runs_json(fake)
    assert '"status": 200' in all_runs_json(fake)


def test_step_is_a_child_inside_a_trace_and_silent_outside(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    lookup = tracing.step("Open Food Facts lookup", outputs=lambda r: {"result": r})(lambda: "not found")
    assert lookup() == "not found"  # no parent: no run of its own
    tracing.client().flush()
    assert not fake.created
    tracing.traced("scan")(lambda: lookup())()
    tracing.client().flush()
    parent = next(r for r in fake.created if r["name"] == "scan")
    child = next(r for r in fake.created if r["name"] == "Open Food Facts lookup")
    assert child["parent_run_id"] == parent["id"]


def test_note_adds_metadata_to_the_current_run(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)

    def body():
        tracing.note(model="claude-haiku-5-5", input_tokens=10)
        return "ok"

    tracing.traced("label read")(body)()
    tracing.note(ignored=True)  # outside any run: nothing happens
    tracing.client().flush()
    text = all_runs_json(fake)
    assert "claude-haiku-5-5" in text and "input_tokens" in text and "ignored" not in text


def test_event_records_a_root_run_in_the_thread(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    tracing.event("label saved", "0123", outcome="saved")
    tracing.client().flush()
    run = next(r for r in fake.created if r["name"] == "label saved")
    assert run.get("parent_run_id") is None and metadata(run)["thread_id"] == "0123"
    assert "saved" in all_runs_json(fake)


def test_off_step_note_event_make_no_client(monkeypatch):
    monkeypatch.setattr(langsmith, "Client", no_client)
    assert tracing.step("s")(lambda: 1)() == 1
    assert tracing.traced("t", thread=lambda: "x", outputs=lambda r: {})(lambda: 2)() == 2
    tracing.note(a=1)
    tracing.event("e", "x", a=1)


def test_langsmith_down_never_breaks_event_or_note(monkeypatch):
    turn_on(monkeypatch, FakeLangSmith(fail=True))
    tracing.event("e", "x", a=1)
    assert tracing.traced("t")(lambda: (tracing.note(a=1), 3)[1])() == 3


def test_record_adds_outputs_alongside_the_traced_ones(monkeypatch):
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)

    def body():
        tracing.record(model="claude-haiku-5-5", input_tokens=10)
        return {"status": 200}

    tracing.traced("label read", outputs=lambda r: {"status": r["status"]})(body)()
    tracing.record(ignored=True)  # outside any run: nothing happens
    tracing.client().flush()
    run = next(r for r in fake.created if r["name"] == "label read")
    outputs = {}
    for u in [run] + [u for u in fake.updated if u["id"] == run["id"]]:
        outputs.update(u.get("outputs") or {})
    assert outputs == {"model": "claude-haiku-5-5", "input_tokens": 10, "status": 200}
    assert "ignored" not in all_runs_json(fake)


def test_record_off_or_down_is_harmless(monkeypatch):
    monkeypatch.setattr(langsmith, "Client", no_client)
    tracing.record(a=1)
    turn_on(monkeypatch, FakeLangSmith(fail=True))
    assert tracing.traced("t")(lambda: (tracing.record(a=1), 3)[1])() == 3
