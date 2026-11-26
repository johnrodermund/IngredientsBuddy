"""Daily AI spend ceiling backed by the ai_spend table."""

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.config import Settings
from ingredientsbuddy.llm import Usage
from ingredientsbuddy.models import AiSpend

CACHE_READ_FACTOR = 0.1  # cache reads bill at 10% of the input price
CACHE_WRITE_FACTOR = 1.25  # cache writes bill at 125% of the input price


def cost_of(usage: Usage, settings: Settings) -> float:
    """Dollar cost of one call (or of every part of a combined usage). Unknown model ids raise KeyError."""
    if usage.parts:
        return sum(cost_of(part, settings) for part in usage.parts)
    price_in, price_out = settings.prices_per_mtok[usage.model_id]
    return usage.price_factor * (
        usage.input_tokens * price_in
        + usage.output_tokens * price_out
        + usage.cache_read_tokens * price_in * CACHE_READ_FACTOR
        + usage.cache_creation_tokens * price_in * CACHE_WRITE_FACTOR
    ) / 1e6


def _today():
    return datetime.now(UTC).date()


class Budget:
    """`own_session=True` (the CLI): each record commits on its own short-lived session.

    `own_session=False` (the web scan path): records run on the caller's session and commit with
    its work, so a scan never needs a second pooled connection while it holds one
    (KnowledgeBase.resolve records the spend just before it commits the draft).
    """

    def __init__(self, session: Session, settings: Settings, own_session: bool = True) -> None:
        self.session = session
        self.settings = settings
        self.own_session = own_session

    def can_spend(self) -> bool:
        spent = self.session.scalar(select(AiSpend.usd).where(AiSpend.day == _today()))
        return (spent or Decimal(0)) < Decimal(str(self.settings.daily_ai_budget_usd))

    def record(self, usage: Usage) -> float:
        """Add this call's cost to today's row and return it.

        With own_session, written through its own short-lived session and committed there, so the
        spend survives a rollback of the caller's transaction (the API call was billed regardless).
        Otherwise executed on the caller's session, uncommitted.
        """
        cost = cost_of(usage, self.settings)
        stmt = insert(AiSpend).values(day=_today(), usd=Decimal(str(cost)))
        upsert = stmt.on_conflict_do_update(
            index_elements=["day"], set_={"usd": AiSpend.usd + stmt.excluded.usd}
        )
        if not self.own_session:
            self.session.execute(upsert)
            return cost
        with Session(self.session.get_bind()) as own:
            own.execute(upsert)
            own.commit()
        return cost
