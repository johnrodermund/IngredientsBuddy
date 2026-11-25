import math
import time

from ingredientsbuddy.llm import IngredientDraft, LLMUnavailable, Usage

DIM = 384
_USAGE = Usage(model_id="fake", input_tokens=1, output_tokens=1)


def angled(degrees: float) -> list[float]:
    """Unit vector whose cosine with angled(0) is cos(degrees)."""
    rad = math.radians(degrees)
    v = [0.0] * DIM
    v[0], v[1] = math.cos(rad), math.sin(rad)
    return v


class FakeEmbedder:
    """Known strings map to fixed vectors; unknown strings get their own orthogonal axis."""

    dim = DIM

    def __init__(self, known: dict[str, list[float]] | None = None) -> None:
        self.known = dict(known or {})
        self._next_axis = 10

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            if t not in self.known:
                v = [0.0] * DIM
                v[self._next_axis] = 1.0
                self._next_axis += 1
                self.known[t] = v
            out.append(self.known[t])
        return out


def make_draft(name: str, aliases: list[str] | None = None, short_label: str | None = None) -> IngredientDraft:
    return IngredientDraft(
        canonical_name=name,
        short_label=short_label or f"{name} label",
        aliases=aliases or [],
        step=2,
        step_reason="test",
        default_role="functional",
        source_materials=[],
        allergens=[],
        source_unclear=False,
        description=f"{name} description",
        references=[],
    )


class FakeLLM:
    def __init__(
        self,
        drafts: dict[str, IngredientDraft] | None = None,
        same: bool = False,
        delay: float = 0.0,
        unavailable: bool = False,
        refuse: bool = False,
    ) -> None:
        self.drafts = drafts or {}
        self.same = same
        self.delay = delay
        self.unavailable = unavailable
        self.refuse = refuse
        self.calls: list[tuple] = []

    def research(self, name: str, context: str):
        self.calls.append(("research", name, context))
        if self.delay:
            time.sleep(self.delay)
        if self.unavailable:
            raise LLMUnavailable("down")
        if self.refuse:
            return None, _USAGE
        return self.drafts.get(name) or make_draft(name), _USAGE

    def same_ingredient(self, a: str, b: str):
        self.calls.append(("same", a, b))
        if self.unavailable:
            raise LLMUnavailable("down")
        return self.same, _USAGE


class FakeBudget:
    def __init__(self, allow: bool = True) -> None:
        self.allow = allow
        self.recorded: list[Usage] = []

    def can_spend(self) -> bool:
        return self.allow

    def record(self, usage: Usage) -> float:
        self.recorded.append(usage)
        return 0.0
